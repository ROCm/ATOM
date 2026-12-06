#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# Run <command...> as a run: the one lifetime every process and sandbox of a review
# (run_one.sh), and of a harness that starts sandboxes, belongs to.
#   bash _run.sh <command...>     its exit code is the command's (143 when it is stopped)
# A run has an id, the name of a directory made for it with mktemp (REVIEW_PR_RUN_DIR when
# the caller made it, run_one.sh's WORK), and its units:
#   review-pr-<id>.scope       the run itself, its holder: this script again, started by
#                              this one through systemd-run (its pid in RUN_STARTED). The
#                              run is live while this unit is active (run_live), and
#                              nothing else says so.
#   review-pr-<id>.slice       everything the run does, in:
#     review-pr-<id>-body.scope     the command and everything it starts, its background
#                                   jobs included; it dies with the holder
#                                   (_sandbox_run.py tether).
#     review-pr-<id>-<label>.scope  each agent's sandbox (_sandbox.sh sandbox_argv).
# However the command ends, or this script is stopped (TERM, INT), the slice is stopped
# whole, by cgroup (run_end), before it exits. Its holder SIGKILLed ends nothing: its unit is
# then gone, every run_agent of it refuses its next attempt (run_live), and the next
# run's start or preflight.sh stops the slice (sandbox_sweep). A unit name is the
# manager's to grant: a second run whose id is taken is refused, never merged.
set -uo pipefail
_RUN_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$_RUN_HERE/_sandbox.sh"

[ "$#" -gt 0 ] || { echo "usage: _run.sh <command...>" >&2; exit 2; }

# The holder writes RUN_STARTED into the run's directory before anything else, holding
# its pid (the process a SIGKILL of the run is sent to; this script, the caller, passes
# TERM and INT on to it): a directory without it after systemd-run returned is a run
# that never started (no user manager, the unit name taken, systemd-run itself
# failing), which is the runner's (env, exit 9), never the command's exit code. The
# caller removes it once the holder has ended.
RUN_STARTED=.review-pr-run-started
if [ -z "${REVIEW_PR_RUN_HOLDER:-}" ]; then
  made=""
  if [ -z "${REVIEW_PR_RUN_DIR:-}" ]; then
    REVIEW_PR_RUN_DIR=$(mktemp -d "${TMPDIR:-/tmp}/review-pr-XXXXXX") || exit 1
    made=1
  fi
  base="${REVIEW_PR_RUN_DIR##*/}"
  id=$(systemd-escape -- "${base#review-pr-}")
  # In the background, so a TERM or INT sent here (the job's timeout) is passed on to
  # the holder now; in --scope mode systemd-run execs the holder, so $! is its pid.
  systemd-run --user --scope --quiet --collect --unit="review-pr-$id.scope" -- \
    env REVIEW_PR_RUN_HOLDER="$id" REVIEW_PR_RUN_DIR="$REVIEW_PR_RUN_DIR" \
    bash "${BASH_SOURCE[0]}" "$@" <&0 &
  holder=$!
  trap 'kill -TERM "$holder" 2>/dev/null' TERM INT
  rc=0; wait "$holder" || rc=$?
  # A wait a trapped signal cut short returns over 128 while the holder still runs.
  while kill -0 "$holder" 2>/dev/null; do rc=0; wait "$holder" || rc=$?; done
  if [ -e "$REVIEW_PR_RUN_DIR/$RUN_STARTED" ]; then
    rm -f -- "$REVIEW_PR_RUN_DIR/$RUN_STARTED"
  else
    echo "fail env: the run did not start (systemd-run --user --scope exited $rc); nothing ran -- RUNNER-SETUP.md" >&2
    rc=9
  fi
  # The directory this script made, removed when the command left nothing in it
  # (run_one.sh's WORK is that directory, kept on a failure for whoever is paged,
  # removed by run_one.sh itself on success).
  [ -z "$made" ] || rmdir --ignore-fail-on-non-empty -- "$REVIEW_PR_RUN_DIR"
  exit "$rc"
fi

REVIEW_PR_RUN="$REVIEW_PR_RUN_HOLDER"
printf '%s\n' "$$" > "$REVIEW_PR_RUN_DIR/$RUN_STARTED" || exit 9
# The run is over: its slice stopped whole.
trap 'run_end; exit 143' TERM INT
trap run_end EXIT
# In the background, so a signal is taken now, not when the command ends; stdin is
# passed on (a background command's would be /dev/null).
systemd-run --user --scope --quiet --collect --slice="$(run_slice)" \
  --unit="$(sandbox_prefix)body.scope" -- \
  env -u REVIEW_PR_RUN_HOLDER -u REVIEW_PR_RUN_MADE REVIEW_PR_RUN="$REVIEW_PR_RUN" \
  python3 -I "$_RUN_HERE/_sandbox_run.py" tether "$$" -- "$@" <&0 &
wait "$!"
