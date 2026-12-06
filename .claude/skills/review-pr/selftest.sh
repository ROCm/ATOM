#!/usr/bin/env bash
# Guard the bot behaviours a refactor breaks silently, because none of them show up until a
# review fails at 2am:
#
#   1. Failure triage. Every agent failure used to collapse into `fail glm`, so a review that
#      merely ran out of wall clock paged the model owner about a backend that was answering in
#      under a second. A timeout must route to flow; only a real backend fault routes to glm.
#   2. The panel. A finding is posted only on a majority of the verifier seats; a verifier
#      that times out abstains, and a finding short of that majority is held back. No card
#      ever carries a finding no independent reader defended.
#   3. The watchdog's alarm and, just as importantly, its two silences -- see [watchdog] below.
#
# Usage: bash .claude/skills/review-pr/selftest.sh
set -uo pipefail
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ok=0; bad=0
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
t "a backend fault routes to glm" "$(route agent)" "glm"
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
  } | bash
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
  } | bash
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
  } | bash 2>&1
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
  } | bash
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
  # between ::stop-commands:: and the random token that resumes them.
  python3 - "$W/log" "$GATE_SAYS" <<'PY'
import re, sys
lines = open(sys.argv[1]).read().splitlines()
ok = (len(lines) == 3 and re.fullmatch(r"::stop-commands::[0-9a-f]{32}", lines[0])
      and lines[1] == sys.argv[2] and lines[2] == "::" + lines[0].rsplit("::", 1)[1] + "::")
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
suite() {  # <name> <command...>: green on exit 0; its whole output shown when red
  local out rc=0; out=$("${@:2}" 2>&1) || rc=$?
  t "$1" "$rc" "0"
  [ "$rc" -eq 0 ] || printf '%s\n' "$out"
}
suite "the panel posts on a majority of seats, and no agent can reach what decides it" \
  bash "$S/_panel_test.sh" "$S"

shown() {  # <name> <command...>: as suite, with the suite's own check lines shown held
  # or not -- the evidence of what ran, in the log of every run
  local out rc=0; out=$("${@:2}" 2>&1) || rc=$?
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

echo "[replay network]"
# A replay's agents reach the model endpoint and nothing else: not GitHub, not another
# service on the host's loopback; a live review's share the host's network. Real
# sandboxes, a stub model on the host; on a runner that cannot open one this is red.
shown "a replay's sandbox reaches the model endpoint alone" bash "$S/_net_test.sh" "$S"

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

echo "[already reviewed]"
# A head whose newest bot review is on it (scope.json `reviewed`, _scope.reviewed) runs no
# agent: run_one.sh's own reviewed_stop ends the run, green, before run_panel.
stops() {  # <scope.json's reviewed> -> "<exit code> <reached the panel: yes|no>"
  local W; W=$(mktemp -d)
  printf '{"reviewed": %s}\n' "$1" > "$W/scope.json"
  { printf 'W=%s\n' "$W"; lib
    echo 'say() { :; }; fail() { echo "fail $1"; exit 3; }'
    echo 'reviewed_stop; touch "$W/panel"'
  } | bash > /dev/null
  printf '%s %s\n' "$?" "$([ -e "$W/panel" ] && echo yes || echo no)"
  rm -rf "$W"
}
t "a head already reviewed stops the run, green, before any agent" "$(stops true)" "0 no"
t "a head not yet reviewed (one the PR returned to included) goes on" "$(stops false)" "0 yes"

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

echo "[GLM health probe]"
# ANTHROPIC_BASE_URL promises nothing about shape. An on-box OpenAI-compatible GLM answers the
# first probe; an Anthropic-style gateway (serves /v1/messages) needs the second shape tried
# before concluding anything -- and a 404 on BOTH is a probe/shape mismatch, not proof the
# backend is dead, so it must warn and continue rather than page the model owner (class glm).
probe() {  # <1st curl http_code> <2nd curl http_code, or none> -> combined stdout+stderr
  local c1="$1" c2="${2:-000}" cnt; cnt=$(mktemp)
  { echo 'set -uo pipefail'
    echo 'ATOM_GLM_PROBE_TIMEOUT=1'
    echo 'ANTHROPIC_BASE_URL=http://example.invalid'
    # _code / _code2 are each captured via `$(curl ...)`, which forks a subshell -- a plain
    # counter variable bumped inside curl() would reset every call instead of advancing. A
    # file survives the fork.
    printf '_cnt=%q; _c1=%q; _c2=%q\n' "$cnt" "$c1" "$c2"
    lib
    echo 'say() { echo "SAY:$*"; }'
    echo 'fail() { echo "FAIL:$1:$3"; exit 5; }'
    echo 'curl() { local n; n=$(( $(cat "$_cnt") + 1 )); echo "$n" > "$_cnt"; if [ "$n" = 1 ]; then printf "%s" "$_c1"; else printf "%s" "$_c2"; fi; }'
    echo 'glm_probe'
  } | ( echo 0 > "$cnt"; bash ) 2>&1
  rm -f "$cnt"
}
t "OpenAI shape 200 on the first try: healthy, no second probe needed" \
  "$(probe 200 | grep -c 'GLM ok')" "1"
t "OpenAI shape 404, Anthropic shape 200: healthy via the second shape" \
  "$(probe 404 200 | grep -c 'GLM ok')" "1"
t "both shapes 404: warns and proceeds, does not abort" \
  "$(probe 404 404 | grep -c '^FAIL:')" "0"
t "both shapes 404: the warning says probe/shape mismatch, not glm class" \
  "$(probe 404 404 | grep -c 'probe/shape mismatch')" "1"
t "connection failure then 404: still aborts (class glm) -- not both-404" \
  "$(probe 000 404 | grep -c '^FAIL:glm:')" "1"
t "both shapes 500: still aborts (class glm) -- a real backend fault, not a 404" \
  "$(probe 500 500 | grep -c '^FAIL:glm:')" "1"

# Every rule id derive() can emit must be in ALL_RULES. Nothing checked this, and a rename
# proved why it matters: the P->N section rename updated rules.md, MAPPING.md and every
# hit() call, but ALL_RULES is one space-separated string and kept the old ids. Selftest
# stayed 93 green. ALL_RULES is the fallback list handed to the worker when derivation
# fails, so the stale version would have shipped five ids with no body in rules.md --
# a broken fallback that only fires on the path nobody exercises.
_rule_ids_consistent() {
  python3 - "$S" <<'PYEOF'
import ast, inspect, sys, textwrap
sys.path.insert(0, sys.argv[1])
import triage
tree = ast.parse(textwrap.dedent(inspect.getsource(triage.derive)))
emitted = set()
# hit("family-name", "A1 B2 ..."): the rule ids are the second argument, a constant,
# space-separated as derive() itself splits them.
for node in ast.walk(tree):
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "hit" and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)):
        emitted |= set(node.args[1].value.split())
missing = sorted(emitted - set(triage.ALL_RULES.split()))
print("ok" if emitted and not missing else ("empty" if not emitted else "missing:" + ",".join(missing)))
PYEOF
}
t "every id derive() emits is in ALL_RULES" "$(_rule_ids_consistent)" "ok"

# derive() must not read this skill's own source. rules.md and SKILL.md quote the tokens
# they describe, so a diff that only edits the reviewer used to derive the dtype, Triton,
# stream and GPU-buffer families for a diff with none of that surface: 20 rules on
# ATOM#2762, every one inapplicable, and a worker can mistake a noise adjudication for a
# real finding. The mixed case is the one that matters -- skill prose must not pollute a
# diff that also touches real code.
_rules_of() {  # <diff> -> sorted rule ids (what pollution actually changes)
  printf '%s' "$1" | python3 -c '
import sys; sys.path.insert(0, sys.argv[1]); import triage
fams = triage.derive(triage.parse(sys.stdin.read()))
print(" ".join(sorted({r for _, rr in fams for r in rr.split() if r != "NONE"})))' "$S"
}
_fams2() {  # <diff> -> family names
  printf '%s' "$1" | python3 -c '
import sys; sys.path.insert(0, sys.argv[1]); import triage
print(" ".join(f for f, _ in triage.derive(triage.parse(sys.stdin.read()))))' "$S"
}
_kern='diff --git a/atom/model_ops/moe.py b/atom/model_ops/moe.py
--- a/atom/model_ops/moe.py
+++ b/atom/model_ops/moe.py
@@ -1,2 +1,3 @@
+    num_warps = 4
'
# By file type, not directory: a .py under .claude/ is code and gets the code checks (its
# prose still feeds no content family); a .md anywhere is text and gets K1 K2 alone.
_skillcode='diff --git a/.claude/skills/review-pr/triage.py b/.claude/skills/review-pr/triage.py
--- a/.claude/skills/review-pr/triage.py
+++ b/.claude/skills/review-pr/triage.py
@@ -1,2 +1,3 @@
+# prose quoting tl.program_id and fp8_e8m0 and num_warps and cudaMemcpy
'
t "a skills-only code diff derives the code checks" "$(_rules_of "$_skillcode")" \
  "A1 B1 D4 K1 K10 K2 K3 K4 K5 K6 K7 K8 K9"
_prose='diff --git a/atom/README.md b/atom/README.md
--- a/atom/README.md
+++ b/atom/README.md
@@ -1,2 +1,3 @@
+instead of calling aiter. with fp8_e8m0 and num_warps
'
t "a prose-only diff derives only the text checks" "$(_rules_of "$_prose")" "K1 K2"
# A replay's pr.diff is `git diff --binary`: a binary patch carries empty lines, which
# every diff reader here must pass over (an empty line is "in" the string "+-").
t "an empty line in a diff (a binary patch's) is no added or removed line" \
  "$(python3 -c '
import sys; sys.path.insert(0, sys.argv[1]); import triage
d = "diff --git a/x.png b/x.png\nGIT binary patch\nliteral 3\nKcmZ\n\nliteral 0\n\n"
print(triage.comment_dominated(d) is None)' "$S" 2>&1)" "True"
t "prose in a mixed diff feeds no content family" \
  "$(_rules_of "$_kern$_prose")" "$(_rules_of "$_kern")"
_scoped() {  # <path> <head text> -> WORK of a PR changing that one file, as fetch.sh
  # leaves it: scope.json (git's file list) and triage.py's rules.txt and rules.json
  python3 "$S/testdata/scoped_pr.py" "$(mktemp -d)/pr" "$1" "$2"
}
_depth() {  # <path> <head text> -> the depth rules.json records
  python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["depth"])' \
    "$(_scoped "$1" "$2")/rules.json"
}
_expanded() {  # <WORK> <rule id>... -> "ok" when `expand` emits a body for each, and
  # every derived rule has one; else what it lacks. From expand_rules' own return value.
  python3 - "$S" "$@" <<'PYEOF'
import pathlib, sys
S, work, want = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), set(sys.argv[3:])
sys.path.insert(0, str(S))
import triage
rules = (work / "rules.txt").read_text()
_, emitted, missing = triage.expand_rules(rules, (S / "rules.md").read_text())
lacks = sorted(want - set(emitted))
print("ok" if not lacks and not missing else f"no body for {lacks}, missing {missing}")
PYEOF
}
t "skill code is not Quick" \
  "$(_depth .claude/skills/review-pr/triage.py $'# prose quoting tl.program_id and num_warps\n')" "Standard"
t "a prose-only diff is Quick" \
  "$(_depth atom/README.md $'instead of calling aiter. with fp8_e8m0 and num_warps\n')" "Quick"
t "a Tier-2 file is Deep" "$(_depth atom/model_ops/moe.py $'    num_warps = 4\n')" "Deep"
t "a type not on the prose allowlist is code, not Quick" \
  "$(_depth atom/configs/tuned_fmoe.csv $'token,expert\n')" "Standard"

# Everything derived reaches the reviewer. STEP4 was once a `### STEP4` section, which the
# one rules.md reader never saw: derived on every Tier-1 diff, read by nobody. It is a
# `**STEP4 — **` body now, read like every rule. The K family is REVIEW.md's checklist; a
# K id derived and not expanded is a check never asked.
t "a Tier-1 diff with a new condition expands STEP4 and all of K1-K10" \
  "$(_expanded "$(_scoped atom/model_engine/model_runner.py $'    if y:\n')" \
       STEP4 K1 K2 K3 K4 K5 K6 K7 K8 K9 K10)" "ok"

# J1 (process-env-write), the iron rule: product code under atom/ must not leave the process
# environment changed. The first positive is the real instance, hi_contract.py's unrestored
# setdefault that leaked FLYDSL_GPU_ARCH into the M3 mono tests. Every write form counts;
# reads, comparisons, comments, tests/, process_env.py itself (home of the allowed
# forms) and atom/plugin/ (it runs in a host engine's process, which ATOM does not own) do
# not.
_envw() {  # <path> <added line> -> J1 when derived, - otherwise
  printf 'diff --git a/%s b/%s\n--- a/%s\n+++ b/%s\n@@ -1,1 +1,2 @@\n+%s\n' \
    "$1" "$1" "$1" "$1" "$2" | python3 -c '
import sys; sys.path.insert(0, sys.argv[1]); import triage
fams = triage.derive(triage.parse(sys.stdin.read()))
print("J1" if any("J1" in rr.split() for _, rr in fams) else "-")' "$S"
}
_hi=atom/models/deepseek_v41/mono/hi_contract.py
t "the real leak (hi_contract setdefault) derives J1" \
  "$(_envw "$_hi" '    os.environ.setdefault("FLYDSL_GPU_ARCH", "gfx950")')" "J1"
t "every environment write form derives J1" \
  "$(for l in 'os.environ["AITER_LOG_LEVEL"] = "WARNING"' 'os.environ |= extra' \
       'os.environ.update(env)' 'os.environ.pop("MASTER_PORT", None)' 'os.environ.clear()' \
       'del os.environ["X"]' 'os.putenv("X", "1")' 'os.unsetenv("X")' \
       'os.environ["PATH"] += ":/x"' 'os.environ[names[0]] = v'; do
       _envw atom/model_engine/model_runner.py "    $l"; done | sort | uniq -c | tr -s ' ')" " 10 J1"
t "reads, comparisons, comments, tests, process_env.py and plugin code do not" \
  "$(_envw atom/config.py 'x = os.environ.get("ATOM_X")'
     _envw atom/config.py 'if os.environ["X"] == "1":'
     _envw atom/config.py 'cache[os.environ["K"]] = v'
     _envw atom/config.py 'f(os.environ["A"], x[0]=1)'
     _envw atom/config.py '    # os.environ.setdefault("ARCH", "gfx950")'
     _envw atom/config.py 'subprocess.run(cmd, env={**os.environ, "X": "1"})'
     _envw tests/test_x.py 'os.environ["X"] = "1"'
     _envw atom/process_env.py '        os.environ[k] = v'
     _envw atom/plugin/vllm/deepseek_v4_cudagraph_patch.py '        os.environ[BREAKABLE_ENV] = "0"')" \
  "$(printf -- '-\n-\n-\n-\n-\n-\n-\n-\n-')"
t "a J1 diff expands the J1 body" \
  "$(_expanded "$(_scoped "$_hi" $'    os.environ.setdefault("ARCH", "gfx950")\n')" J1)" "ok"

# A diff too large for one pass must SAY so, above the findings. Seven consecutive reviews
# of ATOM#2762 (47 files / 16.6k added) each reported five findings -- the same count a
# 385-line PR gets. The number saturates, so five reads as "these are the problems" when
# it means "five of them". Thresholds are the measured top of 40 merged ATOM PRs (max 19
# files, 3369 added), not a guess.
_cov() {  # <files> <added-lines-per-file> -> the coverage verdict word
  python3 -c '
import sys; sys.path.insert(0, sys.argv[1]); import triage
n, per = int(sys.argv[2]), int(sys.argv[3])
d = "".join(
    f"diff --git a/f{i}.py b/f{i}.py\n--- a/f{i}.py\n+++ b/f{i}.py\n@@ -1,1 +1,{per} @@\n"
    + "".join(f"+line{j}\n" for j in range(per))
    for i in range(n)
)
line = triage.coverage_line(triage.parse(d))
print("BEYOND" if "BEYOND ONE PASS" in line else "OK")' "$S" "$1" "$2"
}
t "a normal-sized diff is within one pass"   "$(_cov 6 50)"    "OK"
t "too many files is flagged as a sample"    "$(_cov 40 10)"   "BEYOND"
t "too many added lines is flagged too"      "$(_cov 5 1000)"  "BEYOND"

# Tests do not count toward reviewability, on either axis. A change of 300 source lines
# with 900 lines of table-driven tests is not what a reviewer loses track of, and counting
# them would flag precisely the PRs that are best covered. The two counts exclude tests
# together so they cannot disagree -- three source files beside nine test files is three
# files of review surface.
_cov_mixed() {  # <src files> <src lines> <test files> <test lines> -> OK|BEYOND
  python3 -c '
import sys; sys.path.insert(0, sys.argv[1]); import triage
sf, sl, tf, tl = (int(x) for x in sys.argv[2:6])
def blk(p, n):
    return f"diff --git a/{p} b/{p}\n--- a/{p}\n+++ b/{p}\n@@ -1,1 +1,{n} @@\n" + "".join(f"+l{i}\n" for i in range(n))
d = "".join(blk(f"atom/f{i}.py", sl) for i in range(sf)) + "".join(blk(f"tests/test_{i}.py", tl) for i in range(tf))
line = triage.coverage_line(triage.parse(d))
print("BEYOND" if "BEYOND ONE PASS" in line else "OK")' "$S" "$1" "$2" "$3" "$4"
}
t "a test-heavy diff is judged on its source only" "$(_cov_mixed 1 300 1 900)" "OK"
t "many test files do not make a diff unreviewable" "$(_cov_mixed 3 10 9 10)" "OK"
t "source lines alone can still exceed the bar"     "$(_cov_mixed 1 600 0 0)" "BEYOND"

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

# The pollution case needs REAL skill prose, not a one-line stand-in: a synthetic hunk
# trips no family and the test passes with the filter removed -- it did, until this was
# measured. testdata/skill_prose.diff is three files cut from ATOM#2762's own diff, and
# with the content filter off they add 18 rule ids (Triton, stream, dtype) to a diff
# whose only real code is one kernel line.
t "skill prose does not pollute a real-code diff" \
  "$(_rules_of "$_kern$(cat "$S/testdata/skill_prose.diff")")" \
  "$(_rules_of "$_kern")"

# A fetch that dies must say why, in the log, in terms the runner can act on. The live run
# this pins: a spent GitHub API quota ended the log mid-sentence after "fetch..." -- errexit
# aborted inside the pipeline before the classification could run, and the exit trap wrote a
# status file while printing nothing. "Check gh auth/token" would also have been the wrong
# advice: the token was fine and a quota was empty, which resets on a clock.
suite "a dead fetch names the cause the runner can act on" bash "$S/_fetchfail_test.sh" "$S"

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
# could tell. The wrapper exists because the value must be ONE executable -- run_one
# appends its own flags -- which a bare `claude-glm --backend kimi` silently is not.
t "the cross-family refuter entrypoint is executable" \
  "$([ -x "$S/refuter-kimi" ] && echo yes || echo no)" "yes"
t "SAME_FAMILY flips when a different refuter is configured" \
  "$(ATOM_REVIEW_AGENT=a ATOM_REVIEW_REFUTER_AGENT=b bash -c '
      AGENT="${ATOM_REVIEW_AGENT:-claude-glm}"
      REFUTER_BIN="${ATOM_REVIEW_REFUTER_AGENT:-$AGENT}"
      [ "$REFUTER_BIN" = "$AGENT" ] && echo 1 || echo 0')" "0"
t "SAME_FAMILY is set when the refuter is left unconfigured" \
  "$(ATOM_REVIEW_AGENT=a bash -c '
      AGENT="${ATOM_REVIEW_AGENT:-claude-glm}"
      REFUTER_BIN="${ATOM_REVIEW_REFUTER_AGENT:-$AGENT}"
      [ "$REFUTER_BIN" = "$AGENT" ] && echo 1 || echo 0')" "1"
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

echo "=== $ok green / $bad red ==="
[ "$bad" -eq 0 ]
