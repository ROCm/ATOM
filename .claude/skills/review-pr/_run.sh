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
#                              this one through systemd-run. The
#                              run is live while this unit is active (run_live), and
#                              nothing else says so.
#   review-pr-<id>.slice       everything the run does, in:
#     review-pr-<id>-body.scope     the command and everything it starts, its background
#                                   jobs included; it dies with the holder
#                                   (_sandbox_run.py tether).
#     review-pr-<id>-<label>.scope  each agent's sandbox (_sandbox.sh sandbox_argv).
# However the command ends, or this script is sent TERM, the slice is stopped whole, by
# cgroup (run_end), before it exits. TERM is the one signal it takes: its caller
# (run_one.sh) starts it in the background, where a non-interactive bash ignores INT and
# no trap can take it back, so run_one.sh passes INT on as TERM. Its holder SIGKILLed ends nothing: its unit is
# then gone, every run_agent of it refuses its next attempt (run_live), and the next
# run's start or preflight.sh stops the slice (sandbox_sweep). A unit name is the
# manager's to grant: a second run whose id is taken is refused, never merged.
set -uo pipefail
_RUN_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$_RUN_HERE/_sandbox.sh"

[ "$#" -gt 0 ] || { echo "usage: _run.sh <command...>" >&2; exit 2; }

# A run started once its work runs: the work's tether (_sandbox_run.py tether) makes the
# file the holder was handed (REVIEW_PR_RUN_STARTED), in the body scope, just before the
# exec. That file lives where the command cannot reach it: in a directory this script
# makes beside the run's and removes itself, its path handed to the holder and by it to
# the tether alone, never in the command's environment. The run's directory is the
# command's to use, and a command that removes it (run_one.sh's success did) still ran.
# No such file once the holder has ended is a run whose work never ran (no user manager,
# a unit name taken, the holder's or the body's systemd-run failing), which is the
# runner's (env, exit 9), never the command's exit code -- unless this script was sent
# TERM, which stopped the run wherever it was (143, no env message).
if [ -z "${REVIEW_PR_RUN_HOLDER:-}" ]; then
  made=""
  if [ -z "${REVIEW_PR_RUN_DIR:-}" ]; then
    REVIEW_PR_RUN_DIR=$(mktemp -d "${TMPDIR:-/tmp}/review-pr-XXXXXX") || exit 1
    made=1
  fi
  mark=$(mktemp -d "${TMPDIR:-/tmp}/review-pr-run-started.XXXXXX") \
    || { [ -z "$made" ] || rmdir -- "$REVIEW_PR_RUN_DIR"; exit 1; }
  base="${REVIEW_PR_RUN_DIR##*/}"
  id=$(systemd-escape -- "${base#review-pr-}")
  # In the background, so a TERM sent here (the job's timeout) is passed on to the holder
  # now; in --scope mode systemd-run execs the holder, so $! is its pid. The trap is set
  # first: a TERM before $! is recorded is held (signalled) and passed on once it is.
  holder="" signalled=""
  trap 'signalled=1; [ -z "$holder" ] || kill -TERM "$holder" 2>/dev/null' TERM
  systemd-run --user --scope --quiet --collect --unit="review-pr-$id.scope" -- \
    env REVIEW_PR_RUN_HOLDER="$id" REVIEW_PR_RUN_DIR="$REVIEW_PR_RUN_DIR" \
    REVIEW_PR_RUN_STARTED="$mark/started" bash "${BASH_SOURCE[0]}" "$@" <&0 &
  holder=$!
  [ -z "$signalled" ] || kill -TERM "$holder" 2>/dev/null
  rc=0; wait "$holder" || rc=$?
  # A wait a trapped signal cut short returns over 128 while the holder still runs.
  while kill -0 "$holder" 2>/dev/null; do rc=0; wait "$holder" || rc=$?; done
  started=""
  [ ! -e "$mark/started" ] || started=1
  rm -rf -- "$mark"
  # A run this script was told to stop is stopped (143), wherever the TERM found its
  # start: a holder TERMed before its work wrote the marker is no runner failure.
  if [ -n "$signalled" ]; then
    rc=143
  elif [ -z "$started" ]; then
    echo "fail env: the run did not start (its holder ended $rc with its work never run: a systemd-run --user --scope failed); nothing ran -- RUNNER-SETUP.md" >&2
    rc=9
  fi
  # The directory this script made is its own to remove, once the run is over: whole when
  # the run succeeded; on a failure kept with what the command left in it (run_one.sh's
  # WORK, for whoever is paged: _run_lib.sh, _drop_worktrees), removed when it is empty.
  if [ -n "$made" ] && [ "$rc" -eq 0 ]; then
    rm -rf -- "$REVIEW_PR_RUN_DIR"
  elif [ -n "$made" ]; then
    rmdir --ignore-fail-on-non-empty -- "$REVIEW_PR_RUN_DIR"
  fi
  exit "$rc"
fi

REVIEW_PR_RUN="$REVIEW_PR_RUN_HOLDER"
# The run is over: its slice stopped whole.
trap 'run_end; exit 143' TERM
trap run_end EXIT
# In the background, so a signal is taken now, not when the command ends; stdin is
# passed on (a background command's would be /dev/null).
systemd-run --user --scope --quiet --collect --slice="$(run_slice)" \
  --unit="$(sandbox_prefix)body.scope" -- \
  env -u REVIEW_PR_RUN_HOLDER -u REVIEW_PR_RUN_STARTED REVIEW_PR_RUN="$REVIEW_PR_RUN" \
  python3 -I "$_RUN_HERE/_sandbox_run.py" tether "$$" "$REVIEW_PR_RUN_STARTED" -- "$@" <&0 &
wait "$!"
