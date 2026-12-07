#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# A run's lifetime (_run.sh) is its units', by the user manager, never a process tree or a
# pid: runs of run_one.sh's own run_agent, each attempt's agent a stub in a scope of the
# run's slice, as a sandbox's is (_sandbox.sh), and asserted:
#   - a run SIGKILLed while its job is between retries (ATOM_REVIEW_RETRIES=3): its job
#     starts no new attempt (run_agent: the run's unit is not active), its work dies with
#     the holder (_sandbox_run.py tether), and the next run's sweep leaves no process and
#     no unit of it;
#   - two runs at once: sweeping one, or ending one (TERM), never touches the other's
#     units;
#   - a cancelled job's review step (the workflow's `run:` text under `bash -e`, sent
#     INT and then TERM, to its own pid alone) leaves no process and no unit, and its
#     status is classified;
#   - a second run whose id is a live run's is refused, and the live run keeps its units;
#   - a run whose work exits on its own while its job and an agent's scope run leaves
#     nothing, with no sweep after it;
#   - the directory a run makes for itself is removed whole when its command succeeds,
#     kept with what a failed one left; a command that removes it and exits 0 exits 0,
#     and so does run_one.sh's own success, end to end (its parts up to the card stubbed);
#   - with no user manager to ask, run_one.sh starts no run and its status says env;
#   - where systemd-run starts no scope, _run.sh exits 9 saying env and leaves no
#     directory it made, and run_one.sh's status says env (its probe is that start);
#   - where the probe passes and the start fails, run_one.sh's status says env, exit 9;
#     where the holder starts and its work's body scope does not, the same, and nothing
#     of the run is left;
#     a run whose holder is SIGKILLed after it started is no env failure, nor is a run
#     TERMed while its holder starts the body (143);
#   - a TERM while run_one.sh probes is classified (run_traps is set before the probe).
# A unit listing the user manager refuses is red, never a placeholder equal to itself.
# Usage: bash _run_test.sh <skill dir>; exit 0 when every case holds.
set -uo pipefail
S="$1"
. "$S/_sandbox.sh"
# Refused up front, before any unit starts, where the user manager cannot do what a run
# needs: list its units as JSON (sandbox_units: busctl --json, which every sweep and
# check below reads) and start a scope with OOMPolicy (systemd 253, as every agent's
# sandbox is started). Each is asked of the user manager itself; a box that cannot answer
# would leave the units this test starts, unlisted and so unswept.
sandbox_units 'review-pr-*' > /dev/null 2>&1 \
  || { echo "  ❌ the user manager's units cannot be listed as JSON (busctl --user --json, _sandbox.sh sandbox_units); nothing was started"; exit 1; }
systemd-run --user --scope --quiet --collect -p OOMPolicy=kill -- true > /dev/null 2>&1 \
  || { echo "  ❌ the user manager starts no scope with OOMPolicy (systemd 253 or later); nothing else was started"; exit 1; }
T=$(mktemp -d); fails=0

check() {  # <name> <got> <want>
  if [ "$2" = "$3" ]; then echo "  ✅ $1"; else echo "  ❌ $1 — got '$2', want '$3'"; fails=1; fi
}

start() {  # <dir> <retry|hang>: a run in <dir> (its id <dir>'s name), a child of this
  # shell; its pid (the caller's, _run.sh's) in STARTED
  local w="$1"
  mkdir -p "$w"
  # The agent: one line a start, then exits 1 with a record saying so (an agent's own
  # failure, retried), or hangs with its record at `running`.
  { printf 'echo attempt >> %q\n' "$w/attempts.log"
    printf 'if [ "$1" = hang ]; then printf %%s %q > %q; exec sleep 300; fi\n' \
      '{"phase": "running", "child_pid": 1}' "$w/status.json"
    printf 'printf %%s %q > %q; exit 1\n' \
      '{"phase": "done", "outcome": "exited", "exit_code": 1, "reason": ""}' "$w/status.json"
  } > "$w/agent.sh"
  { echo 'set -uo pipefail'
    printf '. %q\n' "$S/_run_lib.sh"
    printf 'W=%q\n' "$w"
    echo 'say() { echo "$*" >> "$W/say.log"; }'
    echo 'DEADLINE=$(( $(date +%s) + 3600 )); ATOM_AGENT_TIMEOUT=60; ATOM_REVIEW_RETRIES=3; AGENT_ROOT=$W'
    echo 'SBX_UNIT="$(sandbox_prefix)agent.scope"; echo x > "$W/prompt"'
    echo '{ run_agent a "$W/prompt" "$W/out" "$W/cause" "$W/st" "$W/status.json" \'
    echo '    systemd-run --user --scope --quiet --collect --slice="$(run_slice)" --unit="$SBX_UNIT" -- \'
    printf '    bash "$W/agent.sh" %q\n' "$2"
    echo '  echo "job ended" >> "$W/say.log"; } &'
    echo 'wait; say "the work went on"'
  } > "$w/work.sh"
  REVIEW_PR_RUN_DIR="$w" bash "$S/_run.sh" bash "$w/work.sh" > "$w/run.out" 2>&1 &
  STARTED=$!
}

until_has() {  # <file> <fixed string> [<seconds>]: wait until the file holds it (bounded)
  python3 - "$1" "$2" "${3:-30}" <<'PY'
import sys, time
path, want, deadline = sys.argv[1], sys.argv[2], time.monotonic() + float(sys.argv[3])
while time.monotonic() < deadline:
    try:
        if want in open(path).read():
            break
    except OSError:
        pass
    time.sleep(0.1)
PY
}

units() {  # <dir>: the loaded units of the run in <dir>, one a line; a listing the user
  # manager refused is a name no other call prints (mktemp's), so no check compares it
  # equal to anything, another refused listing included
  sandbox_units "review-pr-$(systemd-escape -- "${1##*/}")*" \
    || mktemp "$T/the-user-manager-did-not-list-units.XXXXXX"
}
left() {  # <dir>: what of the run in <dir> is left: its processes and its units
  pgrep -u "$(id -u)" -af -- "$1/" | sed 's/^/process: /'
  units "$1" | sed 's/^/unit: /'
}
lines() { if [ -f "$1" ]; then wc -l < "$1"; else echo 0; fi; }
kill_holder() {  # <dir>: SIGKILL the run's holder, the one process of its own unit
  systemctl --user kill --signal=SIGKILL -- "review-pr-$(systemd-escape -- "${1##*/}").scope"
}

# Runs A and C are SIGKILLed between attempts; B1 and B2 are bystanders, each with an
# agent running.
A="$T/a/runA"; B1="$T/b/runB1"; B2="$T/b/runB2"; C="$T/c/runC"
start "$A" retry; pa=$STARTED; start "$B1" hang; pb1=$STARTED
start "$B2" hang; pb2=$STARTED; start "$C" retry; pc=$STARTED
for w in "$A" "$C"; do until_has "$w/say.log" "retrying"; done
for w in "$B1" "$B2"; do until_has "$w/attempts.log" "attempt"; done
before_b1=$(units "$B1"); before_b2=$(units "$B2")
check "B1 is live: its slice, its holder, its work and its agent" "$(printf '%s\n' "$before_b1" | wc -l)" 4

# A: SIGKILLed between attempts, then swept.
kill_holder "$A"; wait "$pa" 2>/dev/null
sandbox_sweep
check "a run SIGKILLed between attempts: nothing of it is left after the sweep" "$(left "$A")" ""
check "the sweep leaves a live run's units alone (B1)" "$(units "$B1")" "$before_b1"
check "and another's (B2)" "$(units "$B2")" "$before_b2"

# C: SIGKILLed between attempts, not swept: its job left behind starts no attempt.
kill_holder "$C"; wait "$pc" 2>/dev/null
until_has "$C/say.log" "job ended" 40
check "a job left behind by a SIGKILLed run starts no new attempt" "$(lines "$C/attempts.log")" 1
check "it says the run is over" "$(cat "$C/cause" 2>/dev/null)" killed
check "and the run's work died with its holder" "$(grep -c "the work went on" "$C/say.log")" 0
sandbox_sweep
check "nothing of that run is left after the sweep" "$(left "$C")" ""

# A run whose id is a live run's (B1's: a directory of the same name elsewhere) is
# refused; B1 keeps its units, and its holder its unit.
mkdir -p "$T/other/runB1"
echo true > "$T/other/runB1/work.sh"
rc=0; REVIEW_PR_RUN_DIR="$T/other/runB1" bash "$S/_run.sh" bash "$T/other/runB1/work.sh" \
  > "$T/collide.out" 2>&1 || rc=$?
check "a run whose id is taken is refused" "$([ "$rc" -ne 0 ] && echo refused || echo "ran ($rc)")" refused
check "and the live run with that id keeps its units" "$(units "$B1")" "$before_b1"

# A cancelled job (or one past its timeout-minutes): the runner signals the review
# step's own pid alone, INT, then TERM 7.5 s later, the step a `bash -e` script of the
# workflow's `run:` text. Here the run is held in its first gh call (a stub that waits);
# it ends whole, classified, and B2 keeps its units.
P="$T/step/runS"; mkdir -p "$P/bin" "$P/ws"
{ echo '#!/bin/sh'
  printf 'exec python3 -c %q %q\n' \
    'import sys, time; open(sys.argv[1], "w").write("up"); time.sleep(300)' "$P/gh.up"
} > "$P/bin/gh"; chmod +x "$P/bin/gh"
python3 - "$(git -C "$S" rev-parse --show-toplevel)/.github/workflows/atom-review-bot.yml" \
  "$S" > "$P/step.sh" <<'PY'
import sys, yaml
wf = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
step = next(s for s in wf["jobs"]["review"]["steps"] if s.get("id") == "review")
print(step["run"].replace("${{ steps.rl.outputs.dir }}", sys.argv[2]))
PY
PR=1 GITHUB_REPOSITORY=o/r GITHUB_WORKSPACE="$P/ws" REVIEW_PR_RUN_DIR="$P" \
  PATH="$P/bin:$PATH" bash -e "$P/step.sh" > "$P/out" 2>&1 &
sp=$!
until_has "$P/gh.up" up 60
kill -INT "$sp"
python3 - "$sp" <<'PY'
import os, sys, time
deadline = time.monotonic() + 7.5
while time.monotonic() < deadline:
    try:
        os.kill(int(sys.argv[1]), 0)
    except ProcessLookupError:
        break
    time.sleep(0.1)
PY
kill -TERM "$sp" 2>/dev/null
rc=0; wait "$sp" || rc=$?
check "a cancelled step leaves no process and no unit, its status flow, exit 143" \
  "$rc $(cut -f1 "$P/ws/.atom-review-status" 2>/dev/null) $(left "$P")" "143 flow "
check "and leaves another run's units alone" "$(units "$B2")" "$before_b2"

# B1 and B2 ended (TERM to _run.sh): each whole, the other untouched.
kill -TERM "$pb1"; wait "$pb1" 2>/dev/null
check "ending one run leaves another's units alone" "$(units "$B2")" "$before_b2"
check "a run TERMed: nothing of it is left" "$(left "$B1")" ""
kill -TERM "$pb2"; wait "$pb2" 2>/dev/null
check "and that one ends whole in turn" "$(left "$B2")" ""

# D: the work ends on its own (exit 0) while a background job of it and an agent's scope
# in its slice still run: the run's own end stops them, no sweep after it.
D="$T/d/runD"; mkdir -p "$D"
{ printf '. %q\n' "$S/_sandbox.sh"
  echo 'systemd-run --user --scope --quiet --collect --slice="$(run_slice)" \'
  echo '  --unit="$(sandbox_prefix)agent.scope" -- \'
  printf '  python3 -c %q %q &\n' 'import sys, time; open(sys.argv[1], "w").write("up"); time.sleep(300)' "$D/agent.up"
  printf 'python3 -c %q %q &\n' 'import sys, time; open(sys.argv[1], "w").write("up"); time.sleep(300)' "$D/job.up"
  printf 'python3 - %q %q <<%q\n' "$D/agent.up" "$D/job.up" PY
  echo 'import os, sys, time'
  echo 'deadline = time.monotonic() + 30'
  echo 'while time.monotonic() < deadline and not all(map(os.path.exists, sys.argv[1:])):'
  echo '    time.sleep(0.1)'
  echo 'PY'
  echo 'exit 0'
} > "$D/work.sh"
rc=0; REVIEW_PR_RUN_DIR="$D" bash "$S/_run.sh" bash "$D/work.sh" > "$D/run.out" 2>&1 || rc=$?
check "a run whose work ends on its own while its job and agent run: it ran them" \
  "$rc $(cat "$D/agent.up" "$D/job.up" 2>/dev/null)" "0 upup"
check "and nothing of it is left, with no sweep" "$(left "$D")" ""

# The directory a run makes for itself (no REVIEW_PR_RUN_DIR) is removed whole when its
# command succeeds, and on a failure kept with what it left in it (run_one.sh's WORK),
# removed when it left nothing.
mkdir -p "$T/made"
TMPDIR="$T/made" bash "$S/_run.sh" bash -c 'echo gone > "$REVIEW_PR_RUN_DIR/x"'
check "a run's own directory is removed whole when its command succeeds" "$(ls -A "$T/made")" ""
TMPDIR="$T/made" bash "$S/_run.sh" bash -c 'exit 1'
check "and on a failure, left empty, removed" "$(ls -A "$T/made")" ""
TMPDIR="$T/made" bash "$S/_run.sh" bash -c 'echo kept > "$REVIEW_PR_RUN_DIR/x"; exit 1'
check "and kept with what a failed command left in it" "$(cat "$T"/made/review-pr-*/x 2>/dev/null)" kept

# A command that removes its run's directory and exits 0 (run_one.sh's success tail
# did, its WORK that directory) ran and succeeded: exit 0. The run's start is known
# outside anything the command can touch.
mkdir -p "$T/rmrun"
rc=0; TMPDIR="$T/rmrun" bash "$S/_run.sh" bash -c 'rm -rf -- "$REVIEW_PR_RUN_DIR"' \
  > "$T/rmrun.out" 2>&1 || rc=$?
check "a command that removes its run's directory and exits 0: exit 0, no env message" \
  "$rc $(grep -c 'fail env' "$T/rmrun.out")" "0 0"

# A review that succeeds, end to end: run_one.sh as the workflow step runs it (no run
# directory given, so _run.sh makes one), its parts up to the card stubbed -- its
# _run_lib.sh is the real one with those parts replaced -- and its success tail its own.
# It exits 0 with no status (the publish step runs on success()), and no run directory
# is left.
E="$T/e2e"; mkdir -p "$E/repo/skill" "$E/tmp" "$E/ws" "$E/bin"
git -C "$E/repo" init -q
for f in run_one.sh _run.sh _sandbox.sh _sandbox_run.py _sandbox_net.py; do ln -s "$S/$f" "$E/repo/skill/$f"; done
{ printf '. %q\n' "$S/_run_lib.sh"
  echo 'prompt_gate() { :; }; reviewed_stop() { :; }'
  echo 'fetch_work() { W="$REVIEW_PR_RUN_DIR"; echo fetched > "$W/fetch.out"; }'
  echo 'agent_root() { AGENT_ROOT="$PROJ"; }'
  echo 'run_panel() { NF=1; VERIFIERS=("$AGENT"); }'
  echo 'gate_and_collect() { mkdir -p "$SKILL/reports/PR-$PR"; echo card > "$SKILL/reports/PR-$PR/card.md"; }'
} > "$E/repo/skill/_run_lib.sh"
printf '#!/bin/sh\nexit 0\n' > "$E/bin/gh"; chmod +x "$E/bin/gh"
rc=0; env -u ANTHROPIC_API_KEY -u ANTHROPIC_AUTH_TOKEN CLAUDE_CODE_OAUTH_TOKEN=t \
  PATH="$E/bin:$PATH" TMPDIR="$E/tmp" GITHUB_WORKSPACE="$E/ws" \
  bash "$E/repo/skill/run_one.sh" 1 o/r > "$E/out" 2>&1 || rc=$?
check "a review that succeeds: exit 0, no status, its card, no run directory left" \
  "$rc $(cat "$E/ws/.atom-review-status" 2>/dev/null)$(cat "$E/repo/skill/reports/PR-1/card.md" 2>/dev/null) $(ls -A "$E/tmp")" \
  "0 card "
# None of the agent's credential variables set (_sandbox.sh AGENT_CREDENTIALS): no agent
# could authenticate, so the run stops before fetching anything, as the runner's (env).
rm -rf "$E/repo/skill/reports"
rc=0; env -u ANTHROPIC_API_KEY -u ANTHROPIC_AUTH_TOKEN -u CLAUDE_CODE_OAUTH_TOKEN \
  PATH="$E/bin:$PATH" TMPDIR="$E/tmp" GITHUB_WORKSPACE="$E/ws" \
  bash "$E/repo/skill/run_one.sh" 1 o/r > "$E/out" 2>&1 || rc=$?
check "no agent credential set: exit 5, status env naming the three, nothing fetched" \
  "$rc $(cut -f1 "$E/ws/.atom-review-status" 2>/dev/null) $(grep -c 'none of ANTHROPIC_API_KEY ANTHROPIC_AUTH_TOKEN CLAUDE_CODE_OAUTH_TOKEN is set' "$E/ws/.atom-review-status") $(ls "$E/repo/skill/reports" 2>/dev/null)" \
  "5 env 1 "
rm -f "$E/ws/.atom-review-status"

# No user manager to ask (no XDG_RUNTIME_DIR runtime, no session bus): run_one.sh starts
# no run, and its status names the runner (env), for the notify step to route.
mkdir -p "$T/nomgr"
rc=0; env -u DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR="$T/nomgr/none" GITHUB_WORKSPACE="$T/nomgr" \
  bash "$S/run_one.sh" 1 > "$T/nomgr/out" 2>&1 || rc=$?
check "no user manager: run_one.sh refuses, its status says env, exit 9" \
  "$rc $(cut -f1 "$T/nomgr/.atom-review-status" 2>/dev/null)" "9 env"

# systemd-run starting no scope (a shim first on PATH exits 1, the user manager up):
# _run.sh exits 9 saying env and removes the directory it made; run_one.sh, whose probe
# is that same start, refuses with status env and makes no run directory.
mkdir -p "$T/nostart/bin" "$T/nostart/tmp" "$T/nostart/ws"
printf '#!/bin/sh\nexit 1\n' > "$T/nostart/bin/systemd-run"; chmod +x "$T/nostart/bin/systemd-run"
rc=0; PATH="$T/nostart/bin:$PATH" TMPDIR="$T/nostart/tmp" bash "$S/_run.sh" true \
  > "$T/nostart/run.out" 2>&1 || rc=$?
check "systemd-run starts no scope: _run.sh exits 9, says env, leaves no directory" \
  "$rc $(grep -c '^fail env: the run did not start' "$T/nostart/run.out") $(ls -A "$T/nostart/tmp")" "9 1 "
rc=0; PATH="$T/nostart/bin:$PATH" TMPDIR="$T/nostart/tmp" GITHUB_WORKSPACE="$T/nostart/ws" \
  bash "$S/run_one.sh" 1 > "$T/nostart/one.out" 2>&1 || rc=$?
check "and run_one.sh refuses: status env, exit 9, no run directory" \
  "$rc $(cut -f1 "$T/nostart/ws/.atom-review-status" 2>/dev/null) $(ls -A "$T/nostart/tmp")" "9 env "

# The probe passes and the run's start fails (a shim first on PATH: `-- true` succeeds,
# any other start exits 1): run_one.sh's status says env, it exits 9, no run directory.
mkdir -p "$T/half/bin" "$T/half/tmp" "$T/half/ws"
printf '#!/bin/sh\ncase "$*" in *" -- true") exit 0 ;; esac\nexit 1\n' > "$T/half/bin/systemd-run"
chmod +x "$T/half/bin/systemd-run"
rc=0; PATH="$T/half/bin:$PATH" TMPDIR="$T/half/tmp" GITHUB_WORKSPACE="$T/half/ws" \
  bash "$S/run_one.sh" 1 > "$T/half/out" 2>&1 || rc=$?
check "the probe passes, the start fails: status env, exit 9, no run directory" \
  "$rc $(cut -f1 "$T/half/ws/.atom-review-status" 2>/dev/null) $(ls -A "$T/half/tmp")" "9 env "

# The holder starts and the body scope does not (a shim first on PATH refuses only
# --unit=*-body.scope, every other start is the real systemd-run's): the work never ran,
# so the run did not start: status env, exit 9, nothing of it left, no run directory.
SDRUN=$(command -v systemd-run)
mkdir -p "$T/nobody/bin" "$T/nobody/tmp" "$T/nobody/ws"
{ echo '#!/bin/sh'
  printf 'for a in "$@"; do case "$a" in --unit=*) echo "${a#--unit=}" >> %q ;; esac\n' "$T/nobody/units"
  echo '  case "$a" in --unit=*-body.scope) exit 1 ;; esac; done'
  printf 'exec %q "$@"\n' "$SDRUN"; } > "$T/nobody/bin/systemd-run"
chmod +x "$T/nobody/bin/systemd-run"
rc=0; PATH="$T/nobody/bin:$PATH" TMPDIR="$T/nobody/tmp" GITHUB_WORKSPACE="$T/nobody/ws" \
  bash "$S/run_one.sh" 1 > "$T/nobody/out" 2>&1 || rc=$?
check "the holder starts, the body does not: status env, exit 9, nothing left, no run directory" \
  "$rc $(cut -f1 "$T/nobody/ws/.atom-review-status" 2>/dev/null) $(ls -A "$T/nobody/tmp") $(grep -c . "$T/nobody/units") $({ sandbox_units "$(head -1 "$T/nobody/units" | sed 's/\.scope$//')*" || echo refused; } | grep -c .)" "9 env  2 0"

# _run.sh TERMed (a job's cancel) while its holder starts the body scope, before the work
# wrote the marker (a shim TERMs the holder's parent, then starts the scope as usual): the
# run was stopped, not refused by the runner: exit 143, no env message, nothing left.
M="$T/termmid"; mkdir -p "$M/bin" "$M/runM"
{ echo '#!/bin/sh'
  echo 'case " $* " in *-body.scope*) kill -TERM "$(ps -o ppid= -p "$PPID")" ;; esac'
  printf 'exec %q "$@"\n' "$SDRUN"; } > "$M/bin/systemd-run"
chmod +x "$M/bin/systemd-run"
rc=0; PATH="$M/bin:$PATH" REVIEW_PR_RUN_DIR="$M/runM" bash "$S/_run.sh" bash -c 'exec sleep 3' \
  > "$M/run.out" 2>&1 || rc=$?
check "a TERM while the holder starts the body: exit 143, no env message, nothing left" \
  "$rc $(grep -c 'fail env' "$M/run.out") $(left "$M/runM")" "143 0 "

# The run starts, and its holder is SIGKILLed once its work runs (the run's first gh call,
# a stub, kills the holder's unit): the run started, so its end is no env failure.
H="$T/killed/runH"; mkdir -p "$H/bin" "$H/ws"
printf '#!/bin/sh\nsystemctl --user kill --signal=SIGKILL -- "review-pr-$REVIEW_PR_RUN.scope"\nexec sleep 30\n' \
  > "$H/bin/gh"; chmod +x "$H/bin/gh"
rc=0; PATH="$H/bin:$PATH" GITHUB_WORKSPACE="$H/ws" REVIEW_PR_RUN_DIR="$H" \
  bash "$S/run_one.sh" 1 o/r > "$H/out" 2>&1 || rc=$?
sandbox_sweep
check "a holder SIGKILLed once its work runs: exit 137, status flow, nothing left after the sweep" \
  "$rc $(cut -f1 "$H/ws/.atom-review-status" 2>/dev/null) $(left "$H")" "137 flow "

# A TERM while run_one.sh probes (the shim TERMs its caller, then fails): run_traps,
# set before the probe, classifies it; set after, the run would die with no status.
mkdir -p "$T/termed/bin" "$T/termed/ws"
printf '#!/bin/sh\nkill -TERM "$PPID"\nexit 1\n' > "$T/termed/bin/systemd-run"
chmod +x "$T/termed/bin/systemd-run"
rc=0; PATH="$T/termed/bin:$PATH" GITHUB_WORKSPACE="$T/termed/ws" \
  bash "$S/run_one.sh" 1 > "$T/termed/out" 2>&1 || rc=$?
check "a TERM during the probe: status flow (killed by a signal), exit 143" \
  "$rc $(cut -f1 "$T/termed/ws/.atom-review-status" 2>/dev/null)" "143 flow"

rm -rf "$T"
[ "$fails" -eq 0 ] && echo "ok" || { echo "FAILED"; exit 1; }
