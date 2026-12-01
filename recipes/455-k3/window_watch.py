#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""window_watch.py <client start epoch> <log file> [--margin 5] [--max-after-stop 1200] [--dry-run <events.jsonl>]

For an MLPerf Endpoints agentic run with stop_issuing_on_first_user_complete: false. The performance metrics depend
only on the turns issued inside the performance window (START_PERFORMANCE_TRACKING -> STOP_PERFORMANCE_TRACKING),
and the window's duration ends at the completion of the last of those turns (metrics_table.TrackedBlock). Everything
the client does afterwards (replaying the rest of each started trajectory) only feeds inline accuracy.

This watcher tails the client's live event log (/dev/shm/benchmark_cli_benchmark_*/events/events.jsonl, the newest
one created after <client start epoch>), and once every turn issued before STOP_PERFORMANCE_TRACKING has its
sample.complete, waits --margin s and sends SIGINT to the client process (inference-endpoint), which then writes an
"interrupted" report whose performance metrics are those of the full false-mode run. Reads only the first bytes of
each event line (event type, timestamp, sample uuid). --dry-run replays a finished events.jsonl and only reports.
"""

import argparse
import glob
import os
import re
import signal
import subprocess
import sys
import time

RX = re.compile(
    rb'^\{"event_type":"([a-z_.]+)","timestamp_ns":(\d+),"sample_uuid":"([0-9a-f]*)"'
)


def log(f, msg):
    line = f"{time.strftime('%F %T')} {msg}"
    print(line, flush=True)
    if f:
        f.write(line + "\n")
        f.flush()


def find_events(t0, timeout=900):
    end = time.time() + timeout
    while time.time() < end:
        c = [
            p
            for p in glob.glob("/dev/shm/benchmark_cli_benchmark_*/events/events.jsonl")
            if os.path.getmtime(p) >= t0
        ]
        if c:
            return max(c, key=os.path.getctime)
        time.sleep(5)
    return None


def client_pids():
    out = subprocess.run(
        ["pgrep", "-f", r"\.venv/bin/inference-endpoint benchmark from-config"],
        capture_output=True,
        check=False,
        text=True,
    ).stdout.split()
    return [int(p) for p in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("t0", type=float)
    ap.add_argument("logfile")
    ap.add_argument("--margin", type=float, default=5)
    ap.add_argument("--max-after-stop", type=float, default=1200)
    ap.add_argument("--dry-run")
    a = ap.parse_args()
    with open(a.logfile, "a") as lf:
        return watch(a, lf)


def watch(a, lf):
    path = a.dry_run or find_events(a.t0)
    if not path:
        log(lf, "no events.jsonl appeared; giving up")
        return 1
    log(lf, f"watching {path}")
    t_start = t_stop = None
    issued, done = {}, set()
    pending = None
    stop_seen_wall = None
    last_complete = None
    buf = b""
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 24)
            if not chunk:
                if a.dry_run:
                    break
                if (
                    t_stop is not None
                    and time.time() - stop_seen_wall > a.max_after_stop
                ):
                    log(
                        lf,
                        f"{len(pending)} window turns still open {a.max_after_stop:.0f} s after the stop; "
                        "interrupting anyway",
                    )
                    break
                time.sleep(1)
                continue
            buf += chunk
            lines = buf.split(b"\n")
            buf = lines.pop()
            for ln in lines:
                m = RX.match(ln)
                if not m:
                    continue
                ev, ts, uuid = m.group(1), int(m.group(2)), m.group(3)
                if ev == b"session.start_performance_tracking":
                    t_start = ts
                elif ev == b"session.stop_performance_tracking":
                    t_stop = ts
                    stop_seen_wall = time.time()
                    pending = {u for u, t in issued.items() if u not in done}
                    log(
                        lf,
                        f"STOP_PERFORMANCE_TRACKING at +{(t_stop - t_start) / 1e9:.1f} s; "
                        f"{len(issued)} window turns issued, {len(pending)} still in flight",
                    )
                elif ev == b"sample.issued":
                    if t_start is not None and t_stop is None:
                        issued[uuid] = ts
                elif ev == b"sample.complete":
                    done.add(uuid)
                    if pending is not None and uuid in pending:
                        pending.discard(uuid)
                        last_complete = ts
                        if not pending:
                            break
                elif ev == b"session.ended":
                    log(lf, "session ended by itself")
                    return 0
            if pending is not None and not pending:
                tail = (last_complete - t_stop) / 1e9 if last_complete else 0.0
                log(
                    lf,
                    f"all window turns complete; window = +{(max(last_complete or t_stop, t_stop) - t_start) / 1e9:.1f} s "
                    f"(last window turn {tail:.1f} s after the stop)",
                )
                break
    if a.dry_run:
        return 0
    time.sleep(a.margin)
    pids = client_pids()
    for p in pids:
        try:
            os.kill(p, signal.SIGINT)
        except ProcessLookupError:
            pass
    log(lf, f"SIGINT sent to client pids {pids}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
