#!/usr/bin/env bash
# Guard the bot behaviours a refactor breaks silently, because none of them show up until a
# review fails at 2am:
#
#   1. Failure triage. Every agent failure used to collapse into `fail model`, so a review that
#      merely ran out of wall clock paged the model owner about a backend that was answering in
#      under a second. A timeout must route to flow; only a real backend fault routes to model.
#   2. The panel. A finding is posted only on a majority of the verifier seats; a verifier
#      that times out abstains, and a finding short of that majority is held back. No card
#      ever carries a finding no independent reader defended.
#   3. The watchdog's alarm and, just as importantly, its two silences -- see [watchdog] below.
#
# Usage: [SELFTEST_SCRATCH=<dir outside the checkout>] bash .claude/skills/review-pr/selftest.sh
set -uo pipefail
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ok=0; bad=0
TOP=$(git -C "$S" rev-parse --show-toplevel)
# No test writes into the checkout: what git says of it now is what it says at the end.
STATUS_BEFORE=$(mktemp); git -C "$TOP" status --porcelain -z > "$STATUS_BEFORE"
# Where a test keeps what must sit on the host outside /tmp, a home and the checkout:
# SELFTEST_SCRATCH if set, else the runner's temp directory in CI, else the directory
# that holds the checkout.
SCRATCH="${SELFTEST_SCRATCH:-${RUNNER_TEMP:-$(dirname "$TOP")}}"
# The files the runner hands this step (GITHUB_OUTPUT, GITHUB_ENV, GITHUB_PATH,
# GITHUB_STATE, GITHUB_STEP_SUMMARY) are the job's, never a test's: a copy of each as it
# is now, compared with it at the end (hostile25 P1). Then every GITHUB_* and RUNNER_*
# variable is unset, so every suite below runs as by hand: a script under test that
# reads one sees none, as on a box, and cannot reach the runner's files through it.
GUARD_COPIES=$(mktemp -d); GUARD_FILES=()
for v in GITHUB_OUTPUT GITHUB_ENV GITHUB_PATH GITHUB_STATE GITHUB_STEP_SUMMARY; do
  [ -n "${!v:-}" ] || continue
  GUARD_FILES+=("${!v}")
  [ ! -e "${!v}" ] || cp -- "${!v}" "$GUARD_COPIES/${#GUARD_FILES[@]}"
done
for v in $(compgen -v GITHUB_) $(compgen -v RUNNER_); do unset "$v"; done
t() {  # <name> <got> <want>
  if [ "$2" = "$3" ]; then echo "  ✅ $1"; ok=$((ok + 1))
  else echo "  ❌ $1 — got '$2', want '$3'"; bad=$((bad + 1)); fi
}

lib() {  # emit the line that sources run_one.sh's parts (_run_lib.sh): its defaults and the
  # functions run_one.sh calls, so a harness runs them and not a copy
  printf '. %q\n' "$S/_run_lib.sh"
}
sandboxed() {  # emit the lines that put the agent's sandbox argv in SBX, as run_one does: the
  # agent's time limit is enforced by it, so a timeout is only real through it
  echo 'sandbox_env; d=$(mktemp -d)'
  echo 'sandbox_argv "$d" "$AGENT_ROOT" "$ATOM_AGENT_TIMEOUT"'
}

echo "[failure triage]"
# Run run_one.sh's own agent_fail with fail() stubbed, so the test reads the shipping code
# rather than a copy of it.
route() {  # <class> -> the failure class agent_fail picked
  { echo 'set -euo pipefail'
    lib
    echo 'fail() { echo "$1"; exit 0; }'
    echo 'agent_fail worker "$1" 2'
  } | bash -s -- "$1"
}
t "a timeout routes to flow" "$(route timeout)" "flow"
t "an attempt the budget cannot fit routes to flow" "$(route budget)" "flow"
t "a backend fault routes to model" "$(route agent)" "model"
t "a sandbox that failed is the runner's, never the backend's" "$(route setup)" "env"
t "an agent killed at its bounds is the pipeline's, never the backend's" "$(route killed)" "flow"

# What an attempt's sandbox said happened is its outcome record (_sandbox_run.py), never
# its exit code. A stand-in for the sandbox writes each record shape (or none) and exits
# with a code that would mislead a reader of codes; the attempts are its log files.
attempts() {  # <record JSON, or '' for none> <exit code> [out] -> "<rc> <attempts> <cause>";
  # with `out`, the stand-in also leaves the attempt's output file
  local d; d=$(mktemp -d)
  { echo 'set -uo pipefail'
    echo 'say() { :; }; sleep() { :; }'
    echo 'PROJ=/tmp AGENT_ROOT=/tmp ATOM_REVIEW_RETRIES=3 DEADLINE=$(( $(date +%s) + 3600 ))'
    lib
    printf 'rc=0; run_agent probe /dev/null %s/out %s/cause %s/st %s/status sh -c %q %q %q %q %q || rc=$?\n' \
      "$d" "$d" "$d" "$d" '[ -z "$0" ] || printf "%s" "$0" > "$1"; [ -z "$3" ] || echo x > "$3"; exit "$2"' \
      "$1" "$d/status" "$2" "${3:+$d/out}"
    printf 'n=0; for f in %s/st/*.log; do n=$((n + 1)); done; echo "$rc $n $(cat %s/cause 2>/dev/null)"\n' "$d" "$d"
  } | bash "$S/_run.sh" bash
  rm -rf "$d"
}
_done() { printf '{"phase": "done", "outcome": "%s", "exit_code": %s, "reason": ""}' "$1" "$2"; }
t "an agent exiting 125 is the agent's own failure, retried" "$(attempts "$(_done exited 125)" 125)" "1 3 agent"
t "an agent exiting 124 is no timeout" "$(attempts "$(_done exited 124)" 124)" "1 3 agent"
t "an agent that exits 0 and leaves its output succeeds at once" "$(attempts "$(_done exited 0)" 3 out)" "0 1 "
t "output from an agent that failed is no success" "$(attempts "$(_done exited 3)" 0 out)" "1 3 agent"
t "nor from one whose sandbox says it was killed" "$(attempts '{"phase": "running", "child_pid": 9}' 0 out)" "1 1 killed"
t "a timed-out agent is not retried" "$(attempts "$(_done timed_out null)" 0)" "1 1 timeout"
t "a sandbox that never started the agent is not retried" "$(attempts "$(_done setup_failed null)" 0)" "1 1 setup"
t "no record at all (systemd-run, unshare or python3 failed first) is setup" "$(attempts '' 0)" "1 1 setup"
t "a record left running (the scope's OOM kill) is a kill, not retried" \
  "$(attempts '{"phase": "running", "child_pid": 9}' 137)" "1 1 killed"
t "a sandbox stopped by a signal (a Ctrl-C to its group) is a kill, never setup (env)" \
  "$(attempts "$(_done stopped null)" 1)" "1 1 killed"

# The lines above prove run_agent reads the record. Whether a real sandbox WRITES a
# timeout into it is shown by driving one through run_agent and the agent's real sandbox.
real_timeout() {
  local out; out=$(mktemp)
  { echo 'set -uo pipefail'
    echo 'say() { :; }'
    echo 'PROJ=/tmp AGENT_ROOT=/tmp'
    echo 'DEADLINE=$(( $(date +%s) + 3600 ))'    # plenty of budget; the agent itself times out
    echo 'ATOM_AGENT_TIMEOUT=1'
    lib
    sandboxed
    printf 'run_agent probe /dev/null %s "$d/cause" "$d/st" "$SBX_STATUS" "${SBX[@]}" sh -c "sleep 5"; echo "$? $(cat "$d/cause")"\n' "$out"
  } | bash "$S/_run.sh" bash
  rm -f "$out"
}
t "run_agent itself reports a timeout on a real one" "$(real_timeout)" "1 timeout"

echo "[run budget]"
# AGENT_TIMEOUT x RETRIES x (worker+refuter) can exceed the workflow's timeout-minutes, and a run
# killed at the job cap dies with no classified status at all. run_agent must refuse to start an
# attempt that cannot fit, and must report it as the budget's.
# The cause has a file of its own, named by the caller: never derived from another path,
# which may be /dev/null (where `<path>.cause` cannot be created).
budget_guard() {
  local d; d=$(mktemp -d)
  { echo 'set -uo pipefail'
    echo 'say() { :; }'
    echo 'PROJ=/tmp AGENT_ROOT=/tmp'
    echo 'DEADLINE=0'                  # the whole budget is already spent
    echo 'ATOM_AGENT_TIMEOUT=2400'
    lib
    printf 'run_agent probe /dev/null /dev/null %s/cause %s/st %s/status true; echo "$? $(cat %s/cause)"\n' \
      "$d" "$d" "$d" "$d"
  } | bash "$S/_run.sh" bash 2>&1
  rm -rf "$d"
}
t "an attempt that cannot fit the budget is refused, its cause in its file" \
  "$(budget_guard)" "1 budget"

# Out-of-budget and ran-out-of-clock have opposite fixes. Telling someone to raise
# ATOM_AGENT_TIMEOUT for a budget refusal makes the refusal fire sooner -- the message must
# name the knob that actually helps.
fail_message() {  # <DEADLINE> <ATOM_AGENT_TIMEOUT> <cmd...> -> the text the owner is paged with
  { echo 'set -uo pipefail'
    echo 'say() { :; }'; echo 'PROJ=/tmp AGENT_ROOT=/tmp'
    printf 'DEADLINE=%s\n' "$1"; printf 'ATOM_AGENT_TIMEOUT=%s\n' "$2"; shift 2
    lib
    echo 'fail() { echo "$3"; exit 0; }'
    sandboxed
    # The cause comes back through its file, as from the panel's background agents.
    printf 'run_agent probe /dev/null "$d/out" "$d/cause" "$d/st" "$SBX_STATUS" "${SBX[@]}" %s || true\n' "$*"
    echo 'agent_fail probe "$(cat "$d/cause")" 2'
  } | bash "$S/_run.sh" bash
}
budget_msg=$(fail_message 0 2400 true)
clock_msg=$(fail_message "$(( $(date +%s) + 3600 ))" 1 sh -c '"sleep 5"')
t "a budget refusal names the run budget" \
  "$(printf '%s' "$budget_msg" | grep -c ATOM_RUN_BUDGET)" "1"
t "a budget refusal does not blame the agent timeout" \
  "$(printf '%s' "$budget_msg" | grep -c 'raise it in the runner .env')" "0"
t "a real timeout still names the agent timeout" \
  "$(printf '%s' "$clock_msg" | grep -c ATOM_AGENT_TIMEOUT)" "1"

echo "[gate call site]"
# `python3 _panel.py gate ...` bare under `set -euo pipefail` exits the script on a red
# gate, so the EXIT trap reports "exited unexpectedly with no classified failure" --
# while the gate said plainly why. The call site classifies it, and the gate's own
# output is in the log; the gate's stand-in says what a red gate says.
GATE_SAYS="PANEL NOT VOTED: 2 finding(s) and no verifier ballot"
gate_site() {  # <rc of the gate> -> "<class or none> <reached collect: yes|no>", and a
  # line saying so when the log is not exactly the gate's own output
  local W; W=$(mktemp -d)
  { echo 'set -euo pipefail'
    printf 'W=%s\nSKILL=%s\nPROJ=/tmp\n' "$W" "$S"
    lib
    echo 'say() { :; }'
    echo 'fail() { printf "%s" "$1" > "$W/class"; exit 0; }'
    printf 'python3() { [ "$2" = gate ] || return 0; echo %q; return %s; }\n' "$GATE_SAYS" "$1"
    echo 'gate_and_collect'
    echo 'touch "$W/collected"'
  } | bash > "$W/log"
  printf '%s %s\n' "$(cat "$W/class" 2>/dev/null || echo none)" \
    "$([ -e "$W/collected" ] && echo yes || echo no)"
  # The gate's output quotes the PR's paths and the finders' text: in the log, it sits
  # between ::stop-commands:: and the random token that resumes them, which log_untrusted
  # puts on a line of its own after an empty one.
  python3 - "$W/log" "$GATE_SAYS" <<'PY'
import re, sys
lines = open(sys.argv[1]).read().splitlines()
ok = (len(lines) == 4 and re.fullmatch(r"::stop-commands::[0-9a-f]{32}", lines[0])
      and lines[1] == sys.argv[2] and lines[2] == ""
      and lines[3] == "::" + lines[0].rsplit("::", 1)[1] + "::")
if not ok:
    print("the log is not the gate's output, commands stopped:", lines)
PY
  rm -rf "$W"
}
t "a red gate is a classified failure (flow), its own output in the log" "$(gate_site 1)" "flow no"
t "a green gate falls through to collect" "$(gate_site 0)" "none yes"

echo "[panel]"
# The panel is run_one.sh's own run_panel (_run_lib.sh), with the real run_agent,
# _sandbox.sh and _panel.py and stub agents in real bwrap sandboxes: the knobs set the
# counts, a majority of seats posts, the verifiers fold a duplicate, a timed-out verifier
# abstains, every verifier faulting or timing out is classified, a finder that times out
# or fails its gates is named, and no agent can forge a vote, an input or the verdict,
# read a credential, or outlive its sandbox. It fails, never skips, where no bounded
# sandbox opens.
# A suite that starts real sandboxes runs in a process group of its own, and every process
# left in it is killed when it returns, or when this script ends however it ends: on a box
# with no scope to end a sandbox by (or a suite killed mid-case), no sandbox it started
# outlives it.
_GROUPS=$(mktemp)
_kill_groups() { local g; while read -r g; do kill -KILL -- "-$g" 2>/dev/null; done < "$_GROUPS"; }
trap '_kill_groups; rm -f "$_GROUPS"' EXIT
trap 'exit 130' INT TERM
grouped() {  # <command...>, in a session and process group of its own
  local pg rc=0
  setsid "$@" & pg=$!
  echo "$pg" >> "$_GROUPS"
  wait "$pg" || rc=$?
  kill -KILL -- "-$pg" 2>/dev/null
  return "$rc"
}
suite() {  # <name> <command...>: green on exit 0; its whole output shown when red
  local out rc=0; out=$(grouped "${@:2}" 2>&1) || rc=$?
  t "$1" "$rc" "0"
  [ "$rc" -eq 0 ] || printf '%s\n' "$out"
}
suite "the panel posts on a majority of seats, and no agent can reach what decides it" \
  bash "$S/_panel_test.sh" "$S" "$SCRATCH"

shown() {  # <name> <command...>: as suite, with the suite's own check lines shown held
  # or not -- the evidence of what ran, in the log of every run
  local out rc=0; out=$(grouped "${@:2}" 2>&1) || rc=$?
  printf '%s\n' "$out"
  t "$1" "$rc" "0"
}

echo "[sandbox bounds]"
# Each bound is enforced, not only configured: memory past ATOM_SANDBOX_MEMORY is
# OOM-killed, a fork past ATOM_SANDBOX_TASKS gets EAGAIN, a write past ATOM_SANDBOX_FS gets
# ENOSPC, the tmpfs's pages are charged to the memory bound, no process outlives the
# sandbox, and it runs in a session of its own. Real sandboxes; on a runner that cannot
# open one this is red.
shown "every bound of an agent's sandbox is enforced" bash "$S/_bounds_test.sh" "$S"

echo "[sandbox network]"
# Every agent's sandbox reaches its exits and nothing else: a replay's the model
# endpoint, a live review's that and api.github.com:443 (over TLS); from either, not
# github.com, not GitHub's storage hosts, not another service on the host's loopback, not
# an abstract UNIX socket of the host's. Real sandboxes, a stub model on the host; on a
# runner that cannot open one this is red. The filesystem the cgroups are on is said
# first, so the log shows on what these ran.
echo "  cgroup filesystem: $(stat -fc %T /sys/fs/cgroup)"
shown "an agent's sandbox reaches its exits alone, live and replay" bash "$S/_net_test.sh" "$S"

echo "[run lifetime]"
# A run's lifetime is its units', by the user manager (_run.sh): a run SIGKILLed between
# attempts starts no new one and is swept whole; two runs at once never touch each
# other's units; a run whose id is taken is refused. The filesystem the runner's cgroups
# are on is said first, so the log shows on what these ran.
echo "  cgroup filesystem: $(stat -fc %T /sys/fs/cgroup)"
shown "a run's work, jobs and agents end with its units, and no run touches another's" \
  bash "$S/_run_test.sh" "$S"

echo "[agent root]"
# Where the agents run: a replay in its own repository, never the checkout; a replay
# without one runs nothing; a live review in the checkout.
root_of() {  # <ATOM_REVIEW_HEAD or ''> <make W/repo: 1|0> -> AGENT_ROOT, or "fail <class>"
  local W; W=$(mktemp -d)
  [ "$2" = 1 ] && git init -q "$W/repo"
  { printf 'W=%s\nPROJ=/the/checkout\nATOM_REVIEW_HEAD=%s\n' "$W" "$1"
    lib
    echo 'fail() { echo "fail $1"; exit 0; }'
    echo 'agent_root; echo "$AGENT_ROOT"'
  } | bash | { read -r got; [ "$got" = "$W/repo" ] && echo "W/repo" || echo "$got"; }
  rm -rf "$W"
}
t "a replay's agents work in its own repository" "$(root_of abc 1)" "W/repo"
t "a replay without one runs nothing" "$(root_of abc 0)" "fail flow"
t "a live review's agents work in the checkout, a W/repo notwithstanding" "$(root_of '' 1)" \
  "/the/checkout"

echo "[what a kept WORK drops]"
# _drop_worktrees, on every end: the merge target, a git worktree of $PROJ, is removed and
# unregistered; the head images, a plain directory (head_images), are removed as one; the
# text artifacts stay.
dropped() {  # -> "<worktrees $PROJ lists> <merge-target left> <head left> <text left>"
  local P W; P=$(mktemp -d); W=$(mktemp -d)
  git -C "$P" init -q; git -C "$P" -c user.name=t -c user.email=t@t commit -q --allow-empty -m base
  git -C "$P" worktree add -q --detach "$W/merge-target" HEAD
  mkdir -p "$W/head/atom"; echo blob > "$W/head/atom/a.py"; echo card > "$W/card.md"
  { printf 'W=%q\nPROJ=%q\n' "$W" "$P"; lib; echo '_drop_worktrees'; } | bash
  printf '%s %s %s %s\n' "$(git -C "$P" worktree list | grep -c .)" \
    "$([ -e "$W/merge-target" ] && echo yes || echo no)" \
    "$([ -e "$W/head" ] && echo yes || echo no)" "$(cat "$W/card.md")"
  rm -rf "$P" "$W"
}
t "a kept WORK drops the merge target and the head images, keeps its text" "$(dropped)" \
  "1 no no card"

echo "[already reviewed]"
# A head whose newest bot review is on it (scope.json `reviewed`, _scope.reviewed) runs no
# agent: run_one.sh's own reviewed_stop ends the run, green, before run_panel.
stops() {  # <scope.json's reviewed> -> "<exit code> <reached the panel: yes|no> <the
  # head the report records as already reviewed, or none>"
  local W; W=$(mktemp -d)
  mkdir -p "$W/skill"; cp "$S/_collect.py" "$W/skill/"
  printf '{"reviewed": %s}\n' "$1" > "$W/scope.json"
  printf '{"number": 7, "headRefOid": "abc123"}\n' > "$W/pr_meta.json"
  { printf 'W=%s\nSKILL=%s\n' "$W" "$W/skill"; lib
    echo 'say() { :; }; fail() { echo "fail $1"; exit 3; }'
    echo 'reviewed_stop; touch "$W/panel"'
  } | bash > /dev/null
  printf '%s %s %s\n' "$?" "$([ -e "$W/panel" ] && echo yes || echo no)" \
    "$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["head"])' \
      "$W/skill/reports/PR-7/reviewed.json" 2>/dev/null || echo none)"
  rm -rf "$W"
}
t "a head already reviewed stops the run, green, before any agent, and says so in its report" \
  "$(stops true)" "0 no abc123"
t "a head not yet reviewed (one the PR returned to included) goes on" "$(stops false)" "0 yes none"

echo "[watchdog]"
# The watchdog is the one guard that cannot be tested by running it: `issue_comment` workflows
# only ever run from the default branch, so GitHub will not execute that job until this merges.
# Drive the shipping script against a fake API and a fake clock instead.
suite "watchdog_test.py" python3 "$S/watchdog_test.py"

echo "[queue gate]"
# Same reason as the watchdog: the gate only runs from the default branch, so GitHub will not
# execute this until it merges. Drive the shipping script against a fake API and a fixed clock.
suite "queue_gate_test.py" python3 "$S/queue_gate_test.py"

echo "[notify handoff]"
# The report job stays quiet when _notify.py says it already spoke, so that flag must mean a
# comment actually landed. _notify.py returns 0 without posting in four cases -- no status
# file, no token, a POST that threw, and a POST GitHub answered 2xx without creating a comment
# -- and claiming "notified" in any of them would trade a visible failure for a silent one.
# Two of the four need no network and are checked here; _notify_test.py drives main() over a
# fake transport for the two that do.
notified_flag() {  # <status file contents or empty> -> whether _notify.py wrote GITHUB_OUTPUT
  local w o; w=$(mktemp -d); o=$(mktemp)
  [ -n "$1" ] && printf '%s\n' "$1" > "$w/.atom-review-status"
  ( cd "$w" && GITHUB_WORKSPACE="$w" GITHUB_OUTPUT="$o" ATOM_BOT_TOKEN= GITHUB_REPOSITORY= \
      python3 "$S/_notify.py" 42 >/dev/null 2>&1 )
  if [ -s "$o" ]; then echo "wrote"; else echo "nothing"; fi
  rm -rf "$w" "$o"
}
t "no status to report claims nothing" "$(notified_flag '')" "nothing"
t "a report it could not send claims nothing" "$(notified_flag 'flow\tsomething broke')" "nothing"

echo "[lost review]"
# The other end of the watchdog: a review that started and then vanished. Same reason it cannot
# be exercised here -- the job only runs from the default branch.
suite "lost_review_test.py" python3 "$S/lost_review_test.py"

# Families are the kinds of path a PR changes (triage.py FAMILIES, _atom_triage.kind),
# never what a file's text says: rules.md and SKILL.md quote the tokens they describe, and
# a text scan once derived 20 inapplicable rules for a diff that only edited the reviewer
# (ATOM#2762). Each case is a PR in a git repository, as fetch.sh leaves it
# (testdata/scoped_pr.py: scope.json, then triage.py rules from git alone).
_scoped() {  # <path> <head text> [<path> <head text>...] -> WORK of a PR changing those
  # files from "a", as fetch.sh leaves it: scope.json (git's file list), rules.txt, rules.json
  python3 "$S/testdata/scoped_pr.py" "$(mktemp -d)/pr" "$@"
}
_rules() {  # <path> <head text> [...] -> the rule ids rules.json records, sorted
  python3 -c 'import json, sys; print(" ".join(json.load(open(sys.argv[1]))["rules"]))' \
    "$(_scoped "$@")/rules.json"
}
_kern=(atom/model_ops/moe.py $'    num_warps = 4\n')
# By file type, not directory: a .py under .claude/ is code and gets the code checks, and
# no atom/ family, whatever its lines quote (the product rows of any path -- cudagraph's D1
# D4, aiter-dep's B5 E1, fp8's C1 C2, E4, G1, G1b, dispatch-and-state's B1 B2 B6 A3 D10
# F2 -- are its; a knob named in a comment is no call keyword, so no Triton row); a .md
# anywhere is text and gets K1 K2 alone.
t "a skills-only code diff derives the code checks" \
  "$(_rules .claude/skills/review-pr/triage.py $'# prose quoting tl.program_id and fp8_e8m0 and num_warps and cudaMemcpy\n')" \
  "A1 A3 B1 B2 B5 B6 C1 C2 D1 D10 D4 E1 E4 F2 G1 G1b HK4 K1 K10 K2 K3 K4 K5 K6 K7 K8 K9 N6"
_prose=(atom/README.md $'instead of calling aiter. with fp8_e8m0 and num_warps\n')
t "a prose-only diff derives only the text checks" "$(_rules "${_prose[@]}")" "K1 K2"
t "prose in a mixed diff derives no family of its own" \
  "$(_rules "${_kern[@]}" "${_prose[@]}")" "$(_rules "${_kern[@]}")"
_depth() {  # <path> <head text> -> the depth rules.json records
  python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["depth"])' \
    "$(_scoped "$1" "$2")/rules.json"
}
_expanded() {  # <WORK> <rule id>... -> "ok" when `expand` emits a body for each, and
  # every rule rules.json records has one; else what it lacks. From expand_rules' own
  # return value.
  python3 - "$S" "$@" <<'PYEOF'
import json, pathlib, sys
S, work, want = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), set(sys.argv[3:])
sys.path.insert(0, str(S))
import triage
rules = json.loads((work / "rules.json").read_text())["rules"]
_, emitted, missing = triage.expand_rules(rules)
lacks = sorted(want - set(emitted))
print("ok" if not lacks and not missing else f"no body for {lacks}, missing {missing}")
PYEOF
}
t "skill code is not Quick" \
  "$(_depth .claude/skills/review-pr/triage.py $'# prose quoting tl.program_id and num_warps\n')" "Standard"
t "a prose-only diff is Quick" \
  "$(_depth atom/README.md $'instead of calling aiter. with fp8_e8m0 and num_warps\n')" "Quick"
t "a Tier-2 file is Deep" "$(_depth atom/model_ops/moe.py $'    num_warps = 4\n')" "Deep"
# ... and, not being Python, read by nothing: its depth is unknown, so Deep.
t "a type not on the prose allowlist is code, not Quick: Deep" \
  "$(_depth atom/configs/tuned_fmoe.csv $'token,expert\n')" "Deep"
# Depth is the paths' and the imports', not the checklist (hostile13: every change under
# atom/ was Deep): a P/D fix is Standard, a file importing triton Deep.
t "a small P/D fix is Standard" \
  "$(_depth atom/kv_transfer/disaggregation/chunked_prefill.py $'import time\nx = 1\n')" "Standard"
t "a file importing triton is Deep" "$(_depth atom/kv_transfer/k.py $'import triton\n')" "Deep"

# Everything derived reaches the reviewer. STEP4 was once a `### STEP4` section, which the
# one rules.md reader never saw: derived on every Tier-1 diff, read by nobody. It is a
# `**STEP4 — **` body now, read like every rule. The K family is REVIEW.md's checklist; a
# K id derived and not expanded is a check never asked.
t "a Tier-1 diff with a new condition expands STEP4 and all of K1-K10" \
  "$(_expanded "$(_scoped atom/model_engine/model_runner.py $'    if y:\n')" \
       STEP4 K1 K2 K3 K4 K5 K6 K7 K8 K9 K10)" "ok"

# J1 (atom-process-code), the iron rule: product code under atom/ must not leave the process
# environment changed. Derived from the path alone (_atom_triage.kind): every product file
# under atom/, the real leak's file included, whatever its lines say; tests/, process_env.py
# itself (home of the allowed forms) and atom/plugin/ (it runs in a host engine's process,
# which ATOM does not own) do not.
_envw() {  # <path> <added line> -> J1 when derived, - otherwise
  case " $(_rules "$1" "$2"$'\n') " in *" J1 "*) echo J1 ;; *) echo - ;; esac
}
_hi=atom/models/deepseek_v41/mono/hi_contract.py
t "the real leak's file (hi_contract.py) derives J1" \
  "$(_envw "$_hi" '    os.environ.setdefault("FLYDSL_GPU_ARCH", "gfx950")')" "J1"
t "any product file under atom/ derives J1, whatever its lines" \
  "$(_envw atom/config.py 'x = 1'; _envw atom/model_engine/model_runner.py 's = "os.environ"')" \
  "$(printf 'J1\nJ1')"
t "tests, process_env.py and plugin code do not" \
  "$(_envw tests/test_x.py 'os.environ["X"] = "1"'
     _envw atom/process_env.py '        os.environ[k] = v'
     _envw atom/plugin/vllm/deepseek_v4_cudagraph_patch.py '        os.environ[BREAKABLE_ENV] = "0"')" \
  "$(printf -- '-\n-\n-')"
t "a J1 diff expands the J1 body" \
  "$(_expanded "$(_scoped "$_hi" $'    os.environ.setdefault("ARCH", "gfx950")\n')" J1)" "ok"

# A diff too large for one pass must SAY so, above the findings. Seven consecutive reviews
# of ATOM#2762 (47 files / 16.6k added) each reported five findings -- the same count a
# 385-line PR gets. The number saturates, so five reads as "these are the problems" when
# it means "five of them". Thresholds are the measured top of 40 merged ATOM PRs (max 19
# files, 3369 added), not a guess. The counts are git's numstat per file (scope.json).
_cov() {  # <src files> <src lines each> [<test files> <test lines each>] -> OK|BEYOND
  python3 -c '
import sys; sys.path.insert(0, sys.argv[1]); import triage
sf, sl, tf, tl = (int(x) for x in sys.argv[2:6])
files = {f"atom/f{i}.py": {"added": sl} for i in range(sf)}
files.update({f"tests/test_{i}.py": {"added": tl} for i in range(tf)})
print("BEYOND" if "BEYOND ONE PASS" in triage.coverage_line(files) else "OK")' "$S" "$1" "$2" "${3:-0}" "${4:-0}"
}
t "a normal-sized diff is within one pass"   "$(_cov 6 50)"    "OK"
t "too many files is flagged as a sample"    "$(_cov 40 10)"   "BEYOND"
t "too many added lines is flagged too"      "$(_cov 5 1000)"  "BEYOND"

# Tests do not count toward reviewability, on either axis. A change of 300 source lines
# with 900 lines of table-driven tests is not what a reviewer loses track of, and counting
# them would flag precisely the PRs that are best covered. The two counts exclude tests
# together so they cannot disagree -- three source files beside nine test files is three
# files of review surface.
t "a test-heavy diff is judged on its source only" "$(_cov 1 300 1 900)" "OK"
t "many test files do not make a diff unreviewable" "$(_cov 3 10 9 10)" "OK"
t "source lines alone can still exceed the bar"     "$(_cov 1 600 0 0)" "BEYOND"

# The template rewrite stripped the only `HKn` from each Housekeeping row, and
# `expand_rules` finds those rows by that id -- so any diff deriving an HK rule got
# MISSING-RULE-TEXT, rc 1, and fetch.sh aborted the whole review. A `.sh` file, a
# `# TODO`, an `ATOM_` env var or three top-level dirs is enough to trigger it, which
# includes this PR. The ids live in the Check column now, where expand reads them and no
# card ever quotes them.
t "a diff deriving housekeeping rules still expands" \
  "$(w=$(_scoped x.sh $'# TODO fix\nexport ATOM_FOO=1\n')
     hk=$(python3 -c 'import json, sys
print(" ".join(r for r in json.load(open(sys.argv[1]))["rules"] if r.startswith("HK")))' \
       "$w/rules.json")
     if [ -n "$hk" ]; then _expanded "$w" $hk; else echo NO-HK-DERIVED; fi)" "ok"
# check_prompts.py refusing stops the run as `flow`, and its whole output -- which names
# the check that refused -- is in the log. run_one used to report every refusal as
# "prompts drifted" and send the output that named the real one to /dev/null, so the
# owner was told to regenerate files that were fine (aiter#8255, 2026-11-19, against
# prompts that matched SKILL.md verbatim). Each harness runs run_one.sh's own
# prompt_gate (_run_lib.sh), or preflight.sh's preflight_prompts, never a copy.
_gate() {  # <skill dir>: _gate_res "<class> <exit code>" or "passed", _gate_err the log,
  # _gate_msg the failure's message
  local o; o=$(mktemp -d)
  SKILL="$1" bash -c "set -euo pipefail
. '$S/_run_lib.sh'
fail(){ printf '%s' \"\$1 \$2\" > '$o/f'; printf '%s' \"\$3\" > '$o/m'; exit \"\$2\"; }
prompt_gate" 2>"$o/err" >/dev/null
  _gate_res=$(cat "$o/f" 2>/dev/null || echo "passed")
  _gate_err=$(cat "$o/err"); _gate_msg=$(cat "$o/m" 2>/dev/null)
  rm -rf "$o"
}
_stand_in() {  # <python body> -> a skill dir whose check_prompts.py is that stand-in
  local d; d=$(mktemp -d); printf '%s\n' "$1" > "$d/check_prompts.py"; echo "$d"
}
_FOUR_BAD='print("check_prompts: 14 checks")
print("❌ one")
print("❌ two")
print("❌ three")
print("❌ four")
raise SystemExit(4)'
_gate "$(_stand_in "$_FOUR_BAD")"
t "a refusal stops the run as flow" "$_gate_res" "flow 4"
t "and its whole output is in the log" "$_gate_err" \
  "$(printf 'check_prompts: 14 checks\n❌ one\n❌ two\n❌ three\n❌ four')"
t "and the failure says where to read it" "$_gate_msg" \
  "check_prompts.py refused; which check, and why, is its output just above (exit 4)"
_gate "$(_stand_in 'raise SystemExit(7)')"
t "a refusal with no output still says something" "$_gate_msg" \
  "check_prompts.py refused; which check, and why, is its output just above (exit 7)"
_gate "$(_stand_in 'import sys
print("Traceback: boom", file=sys.stderr)
raise SystemExit(1)')"
t "a crash's traceback is in the log" "$_gate_err" "Traceback: boom"

_real() {  # <python snippet run on a copy of the skill> -> that copy's skill dir
  local r d; r=$(mktemp -d); d="$r/.claude/skills/review-pr"
  mkdir -p "$d" "$r/.github/workflows"; cp -r "$S"/. "$d/" 2>/dev/null
  cp "$S/../../../.github/workflows/"*.y*ml "$r/.github/workflows/" 2>/dev/null
  python3 -c "$1" "$d"
  echo "$d"
}
_gate "$(_real 'pass')"
t "the real check_prompts passes on this tree" "$_gate_res" "passed"
_gate "$(_real '
import pathlib,sys
p = pathlib.Path(sys.argv[1], "prompts/worker.md")
p.write_text(p.read_text().replace("**Output rules (strictly enforced):**", "**Output rules:**", 1))
')"
t "a drifted prompt stops the run" "$_gate_res" "flow 4"
# The old gate here forbade any other workflow from using the review runner's label, to
# prop up a box_busy() that counted only its own runs. That ban cost every review in a repo
# the day one landed (aiter#8255). What has to hold instead is that watchdog watches the
# label the job actually runs on.
_gate "$(_real '
import pathlib,sys
p = pathlib.Path(sys.argv[1], "watchdog.py")
p.write_text(p.read_text().replace("RUNNER_LABEL = \"atom-bot\"", "RUNNER_LABEL = \"wrong-box\"", 1))
')"
t "a watchdog watching another label than the review job's stops the run" "$_gate_res" "flow 4"
# A grant of pull-requests write would put a second token with that reach in the job.
_gate "$(_real 'import pathlib, sys
p = pathlib.Path(sys.argv[1]).parents[2] / ".github/workflows/atom-review-bot.yml"
p.write_text(p.read_text().replace("pull-requests: read", "pull-requests: write", 1))')"
t "a workflow that grants pull-requests write stops the run" "$_gate_res" "flow 4"
# A run budget past the job's cap: the job is killed mid-agent with no classified status.
_gate "$(_real 'import pathlib, sys
p = pathlib.Path(sys.argv[1]).parents[2] / ".github/workflows/atom-review-bot.yml"
p.write_text(p.read_text().replace("timeout-minutes: 150", "timeout-minutes: 100", 1))')"
t "a run budget that does not fit the review job's cap stops the run" "$_gate_res" "flow 4"

# preflight.sh's own preflight_prompts: an owner runs preflight when paged, the one moment
# the reason has to be there. Red with all check_prompts said, and counted.
_pf_gate() {  # <skill dir> -> what preflight prints, then the counts
  ok=0 bad=0 bash -c "set -uo pipefail
. '$S/_run_lib.sh'
preflight_prompts '$1'
echo \"ok=\$ok bad=\$bad\"" 2>/dev/null
}
t "preflight shows a refusal whole, and counts it" "$(_pf_gate "$(_stand_in "$_FOUR_BAD")")" \
  "$(printf '  ❌ check_prompts.py refused (exit 4); what it said:\ncheck_prompts: 14 checks\n❌ one\n❌ two\n❌ three\n❌ four\nok=0 bad=1')"
t "and says so when check_prompts prints nothing" "$(_pf_gate "$(_stand_in 'raise SystemExit(7)')")" \
  "$(printf '  ❌ check_prompts.py refused (exit 7); what it said:\n\nok=0 bad=1')"

# The model endpoint is configuration only when it is not Claude Code's default: with
# ANTHROPIC_BASE_URL unset the exit is api.anthropic.com:443, set it follows it. The
# credential is one of _sandbox.sh's AGENT_CREDENTIALS, each enough alone; none set is
# red. Nothing here asks the model: the agent's own answer is preflight's sandbox line.
_pf_model() {  # [NAME=value...] -> preflight --model's lines, then its exit code
  env -u ANTHROPIC_BASE_URL -u ANTHROPIC_API_KEY -u ANTHROPIC_AUTH_TOKEN -u CLAUDE_CODE_OAUTH_TOKEN \
    ATOM_REVIEW_AGENT=true "$@" bash "$S/preflight.sh" --model 2>&1 | sed 's/ — .*//'; echo "rc=${PIPESTATUS[0]}"
}
_pf_lines() {  # <credential line mark> <exit> <rc>
  printf '  ✅ ATOM_REVIEW_AGENT runnable (true)\n  %s an agent credential is set (one of ANTHROPIC_API_KEY ANTHROPIC_AUTH_TOKEN CLAUDE_CODE_OAUTH_TOKEN)\n  ✅ the agents'"'"' exits: the model endpoint (%s) and api.github.com:443\nrc=%s' "$@"
}
for _cred in ANTHROPIC_API_KEY ANTHROPIC_AUTH_TOKEN CLAUDE_CODE_OAUTH_TOKEN; do
  t "preflight's model lines are green with $_cred alone and ANTHROPIC_BASE_URL unset" \
    "$(_pf_model "$_cred=x")" "$(_pf_lines ✅ 'api.anthropic.com:443, the Claude Code default' 0)"
done
t "set, the exit follows it" "$(_pf_model CLAUDE_CODE_OAUTH_TOKEN=x ANTHROPIC_BASE_URL=http://127.0.0.1:9)" \
  "$(_pf_lines ✅ http://127.0.0.1:9 0)"
t "no credential variable set is red" "$(_pf_model ANTHROPIC_FOUNDRY_API_KEY=x)" \
  "$(_pf_lines ❌ 'api.anthropic.com:443, the Claude Code default' 1)"

# The pollution case needs REAL skill prose, not a one-line stand-in: a synthetic hunk
# trips no family and the test passes with the filter removed -- it did, until this was
# measured. This skill's own rules.md, worker prompt and a test file, which quote every
# token they are about, added beside one kernel line.
t "skill prose does not pollute a real-code diff" \
  "$(_rules "${_kern[@]}" .claude/skills/review-pr/rules.md "$(cat "$S/rules.md")" \
       .claude/skills/review-pr/prompts/worker.md "$(cat "$S/prompts/worker.md")" \
       .claude/skills/review-pr/_panel_test.py "$(cat "$S/_panel_test.py")")" \
  "$(_rules "${_kern[@]}")"

# A fetch that dies must say why, in the log, in terms the runner can act on. The live run
# this pins: a spent GitHub API quota ended the log mid-sentence after "fetch..." -- errexit
# aborted inside the pipeline before the classification could run, and the exit trap wrote a
# status file while printing nothing. "Check gh auth/token" would also have been the wrong
# advice: the token was fine and a quota was empty, which resets on a clock.
suite "a dead fetch names the cause the runner can act on" bash "$S/_fetchfail_test.sh" "$S"

# A replay's raw API records are dated after its head, so no agent may be handed them: they
# live outside WORK, and go with fetch.sh however it ends.
suite "a replay's raw records never outlive fetch.sh" bash "$S/_fetchraw_test.sh" "$S"

# A live review's pr.diff is git's from the merge base, as a replay's: a PR over GitHub's
# 20000-line diff cap is reviewed whole, and a gh metadata failure is the runner's, with
# gh's own reason.
suite "a live fetch takes git's diff, uncapped; a dead gh call is env, its cause shown" \
  bash "$S/_livefetch_test.sh" "$S"

# A replay must not hand its agents the answer: the repository they work in holds only what
# the replayed head and the base tip of that time reach -- no later main, no branch carrying
# the fix, no tag, no FETCH_HEAD -- and the skill without its regression cases. And whether
# the PR merges into its merge target is git's merge of the two commits, live or replayed.
suite "a replay's agents get a repository of that time alone; applies is git's merge" \
  bash "$S/_replay_test.sh" "$S"

# check_prompts must work outside a git checkout. It asked git for the repo root, and
# `git rev-parse --show-toplevel` prints an empty string when there is no repo -- making
# the SKILL.md path RELATIVE to the caller's cwd, so the drift check died with
# FileNotFoundError on a `git archive HEAD` export. That export is exactly how a reviewer
# is told to verify, and every trial that passed had been inside a checkout.
_drift_outside_a_repo() {
  # The whole skill tree, at the same depth it sits in the repo, with no .git anywhere --
  # what `git archive HEAD | tar -x` produces. Checks whose inputs are absent skip and
  # still exit 0; what must not happen is the crash that an empty repo-root produced.
  # Reconstruct what the check actually needs -- the skill tree at its repo depth, plus
  # the workflow it reads -- in a directory with no .git. Deliberately NOT `git archive`:
  # this suite is itself meant to run from an export, where there is no repo to archive
  # from, and a guard that only works inside a checkout cannot test leaving one.
  local t; t=$(mktemp -d)
  mkdir -p "$t/.claude/skills" "$t/.github/workflows"
  cp -r "$S" "$t/.claude/skills/review-pr"
  rm -rf "$t/.claude/skills/review-pr/reports"
  cp "$S"/../../../.github/workflows/*review-bot.yml "$t/.github/workflows/" 2>/dev/null
  ( cd /tmp && python3 "$t/.claude/skills/review-pr/check_prompts.py" >/dev/null 2>&1; echo $? )
  rm -rf "$t"
}
t "check_prompts runs outside a git checkout" "$(_drift_outside_a_repo)" "0"


# ATOM_AGENT_TIMEOUT and ATOM_RUN_BUDGET are coupled and nothing else enforces it. A review
# runs two agents in series and the budget gate refuses to START one that cannot finish, so
# raising the per-agent timeout alone leaves the verifiers unable to start: the finders run for
# an hour, no ballot is cast, the review is withheld, and the failure is reported as a
# timeout whose named fix makes it worse. Hit for real while re-reviewing ATOM#2762.
_budget_pair() {  # <agent> <budget> -> rc of run_one's precondition
  ( ATOM_AGENT_TIMEOUT=$1 ATOM_RUN_BUDGET=$2 \
    timeout 20 bash "$S/run_one.sh" 0 x/y >/dev/null 2>&1; echo $? )
}

t "a per-agent timeout that starves the refuter is refused" "$(_budget_pair 5400 7200)" "2"

# A cross-family refuter must be reachable by doing what the comment says. The hook has
# existed since the port and nothing had ever run through it: the refuter fell back to the
# worker's own binary on every recorded run (41+ findings judged, zero killed), and a
# same-family refutation produces artifacts identical to a cross-family one, so no reader
# could tell. Which entrypoint is another family is the runner's configuration
# (ATOM_REVIEW_REFUTER_AGENT), never a name the code recognises.
# Which entrypoint sits in each verifier seat is run_panel's own selection (_run_lib.sh
# second_agent, seat_agent), run here and not a copy: one seat is REFUTER_BIN; with more,
# the second family alternates with the worker's own.
_seats() {  # <AGENT> <REFUTER_BIN> <seats> [ATOM_REVIEW_REFUTER_AGENT] -> each seat's entrypoint
  { lib
    printf 'AGENT=%q; REFUTER_BIN=%q; NV=%q; AGENT_ROOT=/r\n' "$1" "$2" "$3"
    echo 'SECOND="$(second_agent)"; s=(); for k in $(seq "$NV"); do s+=("$(seat_agent "$k")"); done; echo "${s[*]}"'
  } | ATOM_REVIEW_REFUTER_AGENT="${4:-}" bash
}
t "one seat is the refuter, the worker's own when none is configured" \
  "$(_seats worker-a worker-a 1)" "worker-a"
t "one seat is the configured refuter" "$(_seats a b 1 b)" "b"
t "more seats alternate the configured refuter with the worker" \
  "$(_seats worker-a other-b 3 other-b)" "other-b worker-a other-b"
t "more seats are the worker's own when no second family is configured, whatever the worker" \
  "$(_seats worker-a worker-a 3)" "worker-a worker-a worker-a"
echo "[publish]"
# The publish path's guards are pytest cases (_publish_test.py): the --post closure, the
# anchoring rule (GitHub takes or refuses each finding's own file and line; a permalink for
# what it refuses), and no half-posted review. Run them from here so they are not a
# file nobody executes -- a test suite that only runs when someone remembers it is the same
# kind of silence this script exists to break. pytest is not part of the runner's baseline,
# so its absence is reported out loud rather than passed over: a check that did not run is
# not a check that passed, and it is counted red in neither direction here, it is SAID.
if python3 -c "import pytest" 2>/dev/null; then
  suite "_publish_test.py (--post closure, GitHub-decided anchors + permalinks, nothing half-posted)" \
    python3 -m pytest -q -p no:cacheprovider "$S/_publish_test.py"
else
  echo "  ⏭️  _publish_test.py NOT RUN — no pytest on this box. The --post closure, the"
  echo "      anchoring rule (GitHub-decided, permalinks) and the no-half-post rule are"
  echo "      unverified here."
fi

echo "[notify decision]"
# _notify_test.py drives main() over a fake transport: the decision that guarded the first
# live run's silent failure -- set notified=true only when a comment actually landed. The two
# no-network paths are driven above as subprocesses of _notify.py; the posting paths live in
# these pytest cases. Same rule as the publish block: run from here so the suite cannot sit
# as a file nobody executes, and a missing pytest is said out loud, not skipped into silence.
if python3 -c "import pytest" 2>/dev/null; then
  suite "_notify_test.py (created/redirected/empty-2xx/raising transports -> notified only on landing)" \
    python3 -m pytest -q -p no:cacheprovider "$S/_notify_test.py"
else
  echo "  ⏭️  _notify_test.py NOT RUN — no pytest on this box. The notified-only-on-landing"
  echo "      decision is unverified here."
fi

echo "[untrusted text in the log]"
# log_untrusted (_run_lib.sh): what a file holds sits between ::stop-commands:: and the
# token that resumes workflow commands, and that token is a line of its own even when the
# file does not end in a newline (else it is no command, and commands stay stopped).
u=$(mktemp); printf '::error::no final newline' > "$u"
logged=$({ lib; printf 'log_untrusted %q\n' "$u"; } | bash)
t "log_untrusted: after a file with no final newline, the resume token is a line of its own" \
  "$(printf '%s\n' "$logged" | python3 -c '
import re, sys
lines = sys.stdin.read().splitlines()
tok = re.fullmatch(r"::stop-commands::([0-9a-f]{32})", lines[0])
print(bool(tok) and lines[-1] == f"::{tok.group(1)}::" and "::error::no final newline" in lines)')" True
rm -f "$u"

echo "[license headers]"
# Every Python, shell, YAML and shebang script this branch adds has the header CLAUDE.md names
# (_headers.py), against the merge base with main (SELFTEST_BASE, by default origin/main):
# red when git cannot name that base or that list (a shallow clone has no merge base);
# a branch that adds none, a push to main among them, passes.
headers_rc=0
headers=$(python3 "$S/_headers.py" "$(git -C "$S" rev-parse --show-toplevel)" \
  "${SELFTEST_BASE:-origin/main}" 2>&1) || headers_rc=$?
printf '%s\n' "$headers" | sed 's/^/  /'
t "every Python, shell, YAML and shebang script this branch adds has the MIT header" \
  "exit $headers_rc, $(printf '%s\n' "$headers" | grep -c 'no MIT header\|Traceback') without" \
  "exit 0, 0 without"

STATUS_AFTER=$(mktemp); git -C "$TOP" status --porcelain -z > "$STATUS_AFTER"
left=$(cmp -s "$STATUS_BEFORE" "$STATUS_AFTER" && echo none || echo changed)
t "the suite leaves the checkout's git status as it found it" "$left" "none"
[ "$left" = none ] || git -C "$TOP" status --porcelain
rm -f "$STATUS_BEFORE" "$STATUS_AFTER"
touched=none
for i in "${!GUARD_FILES[@]}"; do
  f="${GUARD_FILES[$i]}" copy="$GUARD_COPIES/$((i + 1))"
  if [ -e "$copy" ]; then cmp -s -- "$copy" "$f" || touched="$f"
  elif [ -e "$f" ]; then touched="$f"; fi
done
t "the suite leaves the runner's GITHUB_OUTPUT/ENV/PATH/STATE/STEP_SUMMARY as it found them" \
  "$touched" "none"
rm -rf "$GUARD_COPIES"

echo "=== $ok green / $bad red ==="
[ "$bad" -eq 0 ]
