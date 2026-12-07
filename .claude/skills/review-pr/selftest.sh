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
# Usage: bash .claude/skills/review-pr/selftest.sh
set -uo pipefail
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ok=0; bad=0
TOP=$(git -C "$S" rev-parse --show-toplevel)
# No test writes into the checkout: what git says of it now is what it says at the end.
STATUS_BEFORE=$(mktemp); git -C "$TOP" status --porcelain -z > "$STATUS_BEFORE"
# The files the runner hands this step (GITHUB_OUTPUT, GITHUB_ENV, GITHUB_PATH,
# GITHUB_STATE, GITHUB_STEP_SUMMARY) are the job's, never a test's: a copy of each as it
# is now, compared with it at the end. Then every GITHUB_* and RUNNER_*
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

# An attempt is the agent's exit code and its output file: a stand-in agent exits with a
# code and leaves the output or not; the attempts are its log files.
attempts() {  # <exit code> [out] -> "<rc> <attempts> <cause>"
  local d; d=$(mktemp -d)
  { echo 'set -uo pipefail'
    echo 'say() { :; }; sleep() { :; }'
    echo 'PROJ=/tmp AGENT_ROOT=/tmp ATOM_REVIEW_RETRIES=3 DEADLINE=$(( $(date +%s) + 3600 ))'
    lib
    printf 'rc=0; run_agent probe /dev/null %s/out %s/cause %s/st sh -c %q %q %q || rc=$?\n' \
      "$d" "$d" "$d" '[ -z "$1" ] || echo x > "$1"; exit "$0"' "$1" "${2:+$d/out}"
    printf 'n=0; for f in %s/st/*.log; do n=$((n + 1)); done; echo "$rc $n $(cat %s/cause 2>/dev/null)"\n' "$d" "$d"
  } | bash
  rm -rf "$d"
}
t "an agent that exits 0 and leaves its output succeeds at once" "$(attempts 0 out)" "0 1 "
t "an agent's failure is retried" "$(attempts 3)" "1 3 agent"
t "output from an agent that failed is no success" "$(attempts 3 out)" "1 3 agent"

# A timeout is real only through agent_run's limit: an agent that sleeps past
# ATOM_AGENT_TIMEOUT is stopped, not retried, and its cause is the timeout.
real_timeout() {
  local d; d=$(mktemp -d)
  { echo 'set -uo pipefail'
    echo 'say() { :; }'
    echo 'PROJ=/tmp AGENT_ROOT=/tmp DEADLINE=$(( $(date +%s) + 3600 )) ATOM_AGENT_TIMEOUT=1'
    lib
    printf 'run_agent probe /dev/null %s/out %s/cause %s/st sh -c "sleep 5"; echo "$? $(cat %s/cause)"\n' "$d" "$d" "$d" "$d"
  } | bash
  rm -rf "$d"
}
t "run_agent stops an agent at its time limit and does not retry it" "$(real_timeout)" "1 timeout"

echo "[run budget]"
# run_agent refuses to start an attempt that cannot finish inside the run budget, and
# says so as the budget's, with a message that names the knob that helps.
fail_message() {  # <DEADLINE> <ATOM_AGENT_TIMEOUT> <cmd...> -> the text the owner is paged with
  local d; d=$(mktemp -d)
  { echo 'set -uo pipefail'
    echo 'say() { :; }'; echo 'PROJ=/tmp AGENT_ROOT=/tmp'
    printf 'DEADLINE=%s\n' "$1"; printf 'ATOM_AGENT_TIMEOUT=%s\n' "$2"; shift 2
    lib
    echo 'fail() { echo "$3"; exit 0; }'
    printf 'run_agent probe /dev/null %s/out %s/cause %s/st %s || true\n' "$d" "$d" "$d" "$*"
    printf 'agent_fail probe "$(cat %s/cause)" 2\n' "$d"
  } | bash
  rm -rf "$d"
}
budget_msg=$(fail_message 0 2400 true)
clock_msg=$(fail_message "$(( $(date +%s) + 3600 ))" 1 sh -c '"sleep 5"')
t "a budget refusal names the run budget" \
  "$(printf '%s' "$budget_msg" | grep -c ATOM_RUN_BUDGET)" "1"
t "a budget refusal does not blame the agent timeout" \
  "$(printf '%s' "$budget_msg" | grep -c 'raise it in the runner .env')" "0"
t "a real timeout names the agent timeout" \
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
# The panel is run_one.sh's own run_panel (_run_lib.sh), with the real run_agent and
# _panel.py and stub agents: the knobs set the counts, a majority of seats posts, the
# verifiers fold a duplicate, a timed-out verifier abstains, every verifier faulting or
# timing out is classified, a finder that times out or fails its gates is named, and a
# run TERMed mid-panel leaves no agent running.
suite() {  # <name> <command...>: green on exit 0; its whole output shown when red
  local out rc=0; out=$("${@:2}" 2>&1) || rc=$?
  t "$1" "$rc" "0"
  [ "$rc" -eq 0 ] || printf '%s\n' "$out"
}
suite "the panel posts on a majority of seats" bash "$S/_panel_test.sh" "$S"

echo "[agent permissions]"
# Every agent command (run_panel's finders and verifiers, agent_ping, preflight's) carries
# agent_args: Claude Code's own permissions, no bypass -- the tools it reads with and
# Edit/Write, MCP denied, dontAsk (a call no rule allows is denied), read access to its
# own directory and the read trees, Edit under its own directory, and the read-only
# commands. _panel_test.sh's stub agent refuses any other argv, in a real panel.
_aa() { bash -c ". '$S/_run_lib.sh'; AGENT_ROOT=/r; agent_args /w/finder-1 /w/head /w/ci; printf '%s\n' \"\${AGENT_ARGS[@]}\""; }
t "an agent's argv: its tools, dontAsk, Edit under its own directory, the read-only commands" "$(_aa)" \
  "$(printf '%s\n' --tools Read,Grep,Glob,Edit,Write,Bash --disallowedTools 'mcp__*' --permission-mode dontAsk \
       --add-dir /w/finder-1 /w/head /w/ci --allowedTools 'Edit(//w/finder-1/**)' \
       'Bash(git log *)' 'Bash(git show *)' 'Bash(git blame *)' 'Bash(git diff *)' \
       'Bash(git grep *)' 'Bash(git cat-file *)' 'Bash(git ls-files *)' \
       'Bash(git ls-tree *)' 'Bash(git rev-parse *)' 'Bash(git merge-base *)' \
       'Bash(git apply --check *)' 'Bash(wc *)' 'Bash(curl -s https://api.github.com/*)' \
       'Bash(python3 /r/.claude/skills/review-pr/_panel.py union *)' -p)"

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
  local W K; W=$(mktemp -d); K=$(mktemp -d)
  cp "$S/_collect.py" "$K/"
  printf '{"reviewed": %s}\n' "$1" > "$W/scope.json"
  printf '{"number": 7, "headRefOid": "abc123"}\n' > "$W/pr_meta.json"
  { printf 'W=%s\nSKILL=%s\nPROJ=%s\n' "$W" "$K" "$K"; lib
    echo 'say() { :; }; fail() { echo "fail $1"; exit 3; }'
    echo 'reviewed_stop; touch "$W/panel"'
  } | bash > /dev/null
  printf '%s %s %s\n' "$?" "$([ -e "$W/panel" ] && echo yes || echo no)" \
    "$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["head"])' \
      "$K/reports/PR-7/reviewed.json" 2>/dev/null || echo none)"
  rm -rf "$W" "$K"
}
t "a head already reviewed stops the run, green, before any agent, and says so in its report" \
  "$(stops true)" "0 no abc123"
t "a head not yet reviewed (one the PR returned to included) goes on" "$(stops false)" "0 yes none"

echo "[watchdog]"
# watchdog_test.py, queue_gate_test.py and lost_review_test.py are scripts (no pytest
# cases): this is where they run, each against a fake API and clock.
suite "watchdog_test.py" python3 "$S/watchdog_test.py"

echo "[queue gate]"
suite "queue_gate_test.py" python3 "$S/queue_gate_test.py"

echo "[notify handoff]"
# notified=true reaches GITHUB_OUTPUT only when a comment landed. The two no-network cases
# (no status, no token) here; _notify_test.py drives the posting ones.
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
suite "lost_review_test.py" python3 "$S/lost_review_test.py"

# Each case is a PR in a git repository, as fetch.sh leaves it (testdata/scoped_pr.py).
_scoped() {  # <path> <head text> [<path> <head text>...] -> WORK of a PR changing those
  # files from "a": scope.json, rules.txt, rules.json
  python3 "$S/testdata/scoped_pr.py" "$(mktemp -d)/pr" "$@"
}
_rules() {  # <path> <head text> [...] -> the rule ids rules.json records, sorted
  python3 -c 'import json, sys; print(" ".join(json.load(open(sys.argv[1]))["rules"]))' \
    "$(_scoped "$@")/rules.json"
}
_kern=(atom/model_ops/moe.py $'    num_warps = 4\n')
# A diff too large for one pass says so (triage.coverage_line); thresholds are the measured
# top of 40 merged ATOM PRs. Tests count on neither axis.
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

t "a test-heavy diff is judged on its source only" "$(_cov 1 300 1 900)" "OK"
t "many test files do not make a diff unreviewable" "$(_cov 3 10 9 10)" "OK"
t "source lines alone can still exceed the bar"     "$(_cov 1 600 0 0)" "BEYOND"

# check_prompts.py refusing stops the run as `flow`, its whole output in the log; each
# harness runs _run_lib.sh's prompt_gate or preflight_prompts, never a copy.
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
# The watchdog watches the label the review job runs on.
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

# preflight --model asks each configured agent for its one-word answer, as a review runs it.
_pf_model() {  # <agent> -> preflight --model's lines, then its exit code
  env -u ATOM_REVIEW_REFUTER_AGENT ATOM_REVIEW_AGENT="$1" bash "$S/preflight.sh" --model 2>&1 \
    | sed 's/ — .*//'; echo "rc=${PIPESTATUS[0]}"
}
_ok_agent=$(mktemp); printf '#!/bin/sh\necho ok\n' > "$_ok_agent"; chmod +x "$_ok_agent"
t "preflight's model lines are green for an agent that answers" "$(_pf_model "$_ok_agent")" \
  "$(printf '  ✅ agent runnable (%s)\n  ✅ agent answers a one-word prompt, run as a review runs it (%s)\nrc=0' "$_ok_agent" "$_ok_agent")"
t "and red for one that does not" "$(_pf_model false)" \
  "$(printf '  ✅ agent runnable (false)\n  ❌ agent answers a one-word prompt, run as a review runs it (false)\nrc=1')"
rm -f "$_ok_agent"

# Families are the kinds of path a PR changes, never what a file's text says: this skill's
# own rules.md, worker prompt and a test file (real prose quoting every token) beside one
# kernel line derive what the kernel line alone does.
t "skill prose does not pollute a real-code diff" \
  "$(_rules "${_kern[@]}" .claude/skills/review-pr/rules.md "$(cat "$S/rules.md")" \
       .claude/skills/review-pr/prompts/worker.md "$(cat "$S/prompts/worker.md")" \
       .claude/skills/review-pr/_panel_test.py "$(cat "$S/_panel_test.py")")" \
  "$(_rules "${_kern[@]}")"

# A fetch that dies says why, in the log, in terms the runner can act on.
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

# check_prompts works outside a git checkout (a `git archive` export): the skill tree at
# its repo depth and the workflows, with no .git anywhere.
_drift_outside_a_repo() {
  local t; t=$(mktemp -d)
  mkdir -p "$t/.claude/skills" "$t/.github/workflows"
  cp -r "$S" "$t/.claude/skills/review-pr"
  rm -rf "$t/.claude/skills/review-pr/reports"
  cp "$S"/../../../.github/workflows/*review-bot.yml "$t/.github/workflows/" 2>/dev/null
  ( cd /tmp && python3 "$t/.claude/skills/review-pr/check_prompts.py" >/dev/null 2>&1; echo $? )
  rm -rf "$t"
}
t "check_prompts runs outside a git checkout" "$(_drift_outside_a_repo)" "0"

# run_one.sh refuses a budget that cannot hold both phases' agent timeouts.
_budget_pair() {  # <agent> <budget> -> rc of run_one's precondition
  ( ATOM_AGENT_TIMEOUT=$1 ATOM_RUN_BUDGET=$2 \
    timeout 20 bash "$S/run_one.sh" 0 x/y >/dev/null 2>&1; echo $? )
}
t "a per-agent timeout that starves the verifiers is refused" "$(_budget_pair 5400 7200)" "2"

# Which entrypoint sits in each verifier seat: run_panel's own selection (_run_lib.sh
# second_agent, seat_agent). One seat is REFUTER_BIN; with more, the second family
# (ATOM_REVIEW_REFUTER_AGENT) alternates with the worker's own.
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
