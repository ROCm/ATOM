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
#   review-pr-<id>.scope       the run itself, its holder: this script, the process the
#                              caller started (exec keeps its pid). The run is live while
#                              this unit is active (run_live), and nothing else says so.
#   review-pr-<id>.slice       everything the run does, in:
#     review-pr-<id>-body.scope     the command and everything it starts, its background
#                                   jobs included; it dies with the holder
#                                   (_sandbox_run.py tether).
#     review-pr-<id>-<label>.scope  each agent's sandbox (_sandbox.sh sandbox_argv).
# However the command ends, or this script is stopped (TERM, INT), the slice is stopped
# whole, by cgroup (run_end), before it exits. SIGKILLed, it ends nothing: its unit is
# then gone, every run_agent of it refuses its next attempt (run_live), and the next
# run's start or preflight.sh stops the slice (sandbox_sweep). A unit name is the
# manager's to grant: a second run whose id is taken is refused, never merged.
set -uo pipefail
_RUN_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$_RUN_HERE/_sandbox.sh"

[ "$#" -gt 0 ] || { echo "usage: _run.sh <command...>" >&2; exit 2; }

if [ -z "${REVIEW_PR_RUN_HOLDER:-}" ]; then
  made=""
  if [ -z "${REVIEW_PR_RUN_DIR:-}" ]; then
    REVIEW_PR_RUN_DIR=$(mktemp -d "${TMPDIR:-/tmp}/review-pr-XXXXXX") || exit 1
    made=1
  fi
  base="${REVIEW_PR_RUN_DIR##*/}"
  id=$(systemd-escape -- "${base#review-pr-}")
  exec systemd-run --user --scope --quiet --collect --unit="review-pr-$id.scope" -- \
    env REVIEW_PR_RUN_HOLDER="$id" REVIEW_PR_RUN_DIR="$REVIEW_PR_RUN_DIR" \
    REVIEW_PR_RUN_MADE="$made" bash "${BASH_SOURCE[0]}" "$@"
fi

REVIEW_PR_RUN="$REVIEW_PR_RUN_HOLDER"
# The run is over: its slice stopped whole, and the directory this script made for it
# removed when the command left nothing in it (run_one.sh's WORK is that directory, kept
# on a failure for whoever is paged, removed by run_one.sh itself on success).
run_over() {
  run_end
  [ -z "${REVIEW_PR_RUN_MADE:-}" ] || rmdir --ignore-fail-on-non-empty -- "$REVIEW_PR_RUN_DIR"
}
trap 'run_over; exit 143' TERM INT
trap run_over EXIT
# In the background, so a signal is taken now, not when the command ends; stdin is
# passed on (a background command's would be /dev/null).
systemd-run --user --scope --quiet --collect --slice="$(run_slice)" \
  --unit="$(sandbox_prefix)body.scope" -- \
  env -u REVIEW_PR_RUN_HOLDER -u REVIEW_PR_RUN_MADE REVIEW_PR_RUN="$REVIEW_PR_RUN" \
  python3 -I "$_RUN_HERE/_sandbox_run.py" tether "$$" -- "$@" <&0 &
wait "$!"
