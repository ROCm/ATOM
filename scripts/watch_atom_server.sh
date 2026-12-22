#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# Watch a running ATOM server and print ONE line the moment it is ready, and
# ONE line the moment it breaks. Intended as the command behind the Monitor
# tool, so a fault reaches the operator in seconds rather than at the end of a
# benchmark.
#
# Usage:  bash scripts/watch_atom_server.sh [LOG_FILE] [PORT] [POLL_SECONDS]
#
# Why this exists: `wait_server_ready.sh` answers "is it up YET" and then
# stops looking. Every failure this repo actually hits happens AFTER that:
#
#   - a worker takes a GPU fault mid-run (illegal address, memory access
#     fault) and the API process keeps serving, so `curl /v1/models` still
#     returns 200 while nothing can decode. CLAUDE.md's "verify with GPU, not
#     just HTTP" is exactly this case, and it is the one that looks healthiest.
#   - the NCCL watchdog aborts every rank 600s after a collective wedges.
#   - a rank dies outright and its peers sit in a collective forever.
#
# So this checks three things, not one, and treats ANY of them as fatal. It
# exits on the first, which ends the watch: re-arm it for the next run.

set -uo pipefail

LOG_FILE="${1:-/app/logs_claude/atom_server.log}"
PORT="${2:-8888}"
POLL="${3:-5}"

# Signatures worth waking someone for. Deliberately WIDE: a monitor that only
# greps the happy path is silent through a crashloop, and silence reads as
# "still running". Better a rare false positive than a missed fault.
# NOTE the two spellings. A normal run reports a fault as a Python traceback
# or a HIP error string; under rocm-debug-agent neither appears -- the agent
# prints a wave dump whose marker is "stopped, reason:" (ASSERT_TRAP,
# MEMORY_VIOLATION, ...) and nothing else. A pattern covering only the first
# spelling is silent for exactly the runs you armed it for.
FATAL='Traceback|illegal memory access|HIP error|Memory access fault|HSA_STATUS_ERROR|NCCL error|Watchdog|CUDA error|c10::Error|terminate called|AcceleratorError|Segmentation fault|out of memory|OutOfMemory|stopped, reason|MEMORY_VIOLATION|ASSERT_TRAP|INVALID_OPCODE'

live_workers() {
    # Zombies do NOT count: a crashed worker is reaped into Z state while the
    # API process keeps the port open, which is precisely the case that reads
    # as healthy over HTTP.
    ps -eo stat,comm --no-headers 2>/dev/null | grep 'ATOM::' | grep -vc 'Z' || true
}

http_ok() {
    local code
    code=$(curl -s -m 3 -o /dev/null -w '%{http_code}' "http://localhost:${PORT}/v1/models" 2>/dev/null)
    [ "$code" = "200" ]
}

bound_in_log() {
    # THIS run's server, not whoever holds the port. The launcher truncates
    # LOG_FILE on every start, so a marker found here belongs to this run.
    #
    # Necessary because HTTP 200 proves only that SOMETHING is listening. An
    # orphaned server from a previous run keeps serving /v1/models perfectly
    # while the new one dies on "address already in use" -- and a readiness
    # probe that only curls the port calls that healthy.
    [ -f "$LOG_FILE" ] && grep -q "Uvicorn running" "$LOG_FILE" 2>/dev/null
}

report_fatal() {
    echo "SERVER FAULT: $1"
    if [ -f "$LOG_FILE" ]; then
        grep -iE "$FATAL" "$LOG_FILE" 2>/dev/null | tail -3
    fi
    echo "  live workers: $(live_workers)  http: $(curl -s -m 3 -o /dev/null -w '%{http_code}' "http://localhost:${PORT}/v1/models" 2>/dev/null)"
    # Same grep -c caveat as above: it prints 0 and exits 1 on no match, so a
    # `|| echo '?'` fallback would print both.
    echo "  sched steps : $(grep -c '\[sched\]' "$LOG_FILE" 2>/dev/null)"
}

announced_ready=0
peak_workers=0
# Reported-so-far state. This loop NEVER exits on a fault, it de-duplicates.
#
# The earlier version exited on the first one, which made it useless for the
# case it was written for: a server faults, the watch ends, and everything
# after it -- workers dying one by one, the benchmark hanging against the
# corpse -- happens unobserved. A fault is the START of the interesting part,
# not the end of it. Only the Monitor deadline stops this; re-arm it.
reported_errors=0
last_error_report=0
reported_workers=-1
reported_port_clash=0

log_id() {
    # inode:size. The launcher truncates (or recreates) LOG_FILE on every
    # start, so either moving backwards means a NEW run owns this log.
    stat -c '%i:%s' "$LOG_FILE" 2>/dev/null || echo "none"
}
last_log_id=$(log_id)
last_log_size=$(stat -c '%s' "$LOG_FILE" 2>/dev/null || echo 0)

while true; do
    # A restart under a still-armed watch resets everything this loop
    # remembers. Without it the previous run's peak (32) outlives its
    # processes and the NEXT server's ramp-up -- 1, 2, 3 workers -- is
    # reported as a collapse from 32, which is noise at exactly the moment
    # the operator is waiting for a real signal.
    this_log_id=$(log_id)
    this_log_size=$(stat -c '%s' "$LOG_FILE" 2>/dev/null || echo 0)
    if [ "$this_log_id" != "$last_log_id" ] && [ "$this_log_size" -lt "$last_log_size" ]; then
        echo "WATCH: log truncated -- a new server run owns ${LOG_FILE}; resetting"
        announced_ready=0
        peak_workers=0
        reported_errors=0
        reported_workers=-1
        reported_port_clash=0
    fi
    last_log_id=$this_log_id
    last_log_size=$this_log_size

    workers=$(live_workers)
    [ "$workers" -gt "$peak_workers" ] && peak_workers=$workers

    # 1. Faults written to the log. Counted, not matched: a second, DIFFERENT
    #    fault after the first is exactly what tells you whether the thing is
    #    crashlooping or died once.
    if [ -f "$LOG_FILE" ]; then
        # No `|| echo 0`: grep -c already PRINTS 0 when it matches nothing and
        # exits 1 while doing so, so the fallback appends a second line and
        # the comparison below sees "0\n0" -- not an integer.
        errors=$(grep -ciE "$FATAL" "$LOG_FILE" 2>/dev/null)
        errors=${errors:-0}
        # Rate-limited, because one dying worker keeps appending frames and
        # every poll would otherwise be an event. The FIRST fault is reported
        # at once -- that is the one worth waking for -- and growth after it
        # at most once a minute, which is enough to tell a crashloop from a
        # single death without burying it.
        now=$(date +%s)
        if [ "$errors" -gt "$reported_errors" ]; then
            if [ "$reported_errors" -eq 0 ] || [ $((now - last_error_report)) -ge 60 ]; then
                report_fatal "error signatures $reported_errors -> $errors"
                last_error_report=$now
            fi
            reported_errors=$errors
        fi
    fi

    # 2. Workers gone entirely, or 3. falling while still serving -- the
    #    zombie that defeats a readiness probe. Reported on every CHANGE, so
    #    a slow bleed (32 -> 22 -> 14) is visible as it happens rather than
    #    as one stale number.
    #
    #    Only once THIS run has been ready: before that the count is still
    #    climbing, and every rung of the climb is below some earlier run's
    #    peak. A crash during startup is not lost by the wait -- it writes a
    #    traceback, which check 1 reports regardless of readiness.
    if [ "$announced_ready" = "1" ] && [ "$peak_workers" -gt 0 ] \
        && [ "$workers" -ne "$reported_workers" ]; then
        if [ "$workers" -eq 0 ]; then
            report_fatal "all workers gone (peaked at $peak_workers)"
            reported_workers=$workers
        elif [ "$workers" -lt "$peak_workers" ]; then
            report_fatal "workers $peak_workers -> $workers while http is $(curl -s -m 3 -o /dev/null -w '%{http_code}' "http://localhost:${PORT}/v1/models" 2>/dev/null)"
            reported_workers=$workers
        fi
    fi

    # 4. Startup lost the port to a leftover server. The symptom is a
    #    healthy-looking 200 served by the WRONG process.
    if [ "$reported_port_clash" = "0" ] && [ -f "$LOG_FILE" ] \
        && grep -q "address already in use" "$LOG_FILE" 2>/dev/null; then
        echo "SERVER FAULT: port ${PORT} already in use -- a previous server is"
        echo "  still bound. Anything answering on it is the OLD process."
        ps -eo pid,etimes,args --no-headers 2>/dev/null \
            | grep "atom.entrypoints.openai_server" | grep -v grep \
            | awk '{printf "  stale pid=%s age=%ss\n", $1, $2}' | head -3
        reported_port_clash=1
    fi

    # Ready means THIS run bound the port and its workers are up -- all three,
    # because each alone has a false positive: the log line without workers is
    # a half-started server, the workers without the log line is a server that
    # lost the port, and HTTP alone is whoever happens to be listening.
    if [ "$announced_ready" = "0" ] && [ "$workers" -gt 0 ] && bound_in_log && http_ok; then
        echo "SERVER READY: $workers live workers, http 200, bound by this run"
        announced_ready=1
    fi

    sleep "$POLL"
done
