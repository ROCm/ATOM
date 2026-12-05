#!/usr/bin/env bash
# Guard the bot behaviours a refactor breaks silently, because none of them show up until a
# review fails at 2am:
#
#   1. Failure triage. Every agent failure used to collapse into `fail glm`, so a review that
#      merely ran out of wall clock paged the model owner about a backend that was answering in
#      under a second. A timeout must route to flow; only a real backend fault routes to glm.
#   2. The refuter-timeout downgrade. The worker's card is finished work; a refuter timeout must
#      publish it rather than discard it -- but only by admitting it on the card, which is what
#      the independent gate enforces. If the card edit drifts, the downgrade would start hiding
#      unrefuted findings behind a normal-looking review line.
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

defaults() {  # emit run_one.sh's own default assignments, so a harness cannot drift from them
  sed -n '/^: "${ATOM_RUN_BUDGET/p; /^: "${ATOM_AGENT_TIMEOUT/p' "$S/run_one.sh"
}

echo "[failure triage]"
# Run agent_fail straight out of run_one.sh with fail() stubbed, so the test reads the shipping
# code rather than a copy of it.
route() {  # <rc> -> the failure class agent_fail picked
  { echo 'set -euo pipefail'
    defaults
    echo 'fail() { echo "$1"; exit 0; }'
    sed -n '/^agent_fail()/,/^}/p' "$S/run_one.sh"
    echo 'agent_fail worker "$1" 2'
  } | bash -s -- "$1"
}
t "a timeout routes to flow" "$(route 124)" "flow"
t "a backend fault routes to glm" "$(route 1)" "glm"

# The line above only proves agent_fail routes a 124 correctly. It says nothing about whether
# run_agent still PRODUCES a 124 on a timeout -- and if that regresses to a plain 1, every
# timeout silently becomes a backend fault again while these checks stay green. Drive a real
# timeout through run_agent instead of trusting its return path.
real_timeout() {
  local out; out=$(mktemp)
  { echo 'set -uo pipefail'
    echo 'say() { :; }'
    echo 'PROJ=/tmp'
    echo 'DEADLINE=$(( $(date +%s) + 3600 ))'    # plenty of budget; the agent itself times out
    echo 'ATOM_AGENT_TIMEOUT=1'
    defaults
    sed -n '/^run_agent()/,/^}/p' "$S/run_one.sh"
    printf 'run_agent probe /dev/null %s sh -c "sleep 5"; echo $?\n' "$out"
  } | bash
  rm -f "$out"
}
t "run_agent itself reports 124 on a real timeout" "$(real_timeout)" "124"

echo "[run budget]"
# AGENT_TIMEOUT x RETRIES x (worker+refuter) can exceed the workflow's timeout-minutes, and a run
# killed at the job cap dies with no classified status at all. run_agent must refuse to start an
# attempt that cannot fit, and must report it as the timeout it is.
budget_guard() {
  { echo 'set -uo pipefail'
    echo 'say() { :; }'
    echo 'PROJ=/tmp'
    echo 'DEADLINE=0'                  # the whole budget is already spent
    echo 'ATOM_AGENT_TIMEOUT=2400'
    defaults
    sed -n '/^run_agent()/,/^}/p' "$S/run_one.sh"
    echo 'run_agent probe /dev/null /dev/null true; echo $?'
  } | bash
}
t "an attempt that cannot fit the budget reports a timeout" "$(budget_guard)" "124"

# Out-of-budget and ran-out-of-clock both return 124 so neither gets retried, but they have
# opposite fixes. Telling someone to raise ATOM_AGENT_TIMEOUT for a budget refusal makes the
# refusal fire sooner -- the message must name the knob that actually helps.
fail_message() {  # <DEADLINE> <ATOM_AGENT_TIMEOUT> <cmd...> -> the text the owner is paged with
  { echo 'set -uo pipefail'
    echo 'say() { :; }'; echo 'PROJ=/tmp'
    printf 'DEADLINE=%s\n' "$1"; printf 'ATOM_AGENT_TIMEOUT=%s\n' "$2"; shift 2
    defaults
    echo 'fail() { echo "$3"; exit 0; }'
    sed -n '/^run_agent()/,/^}/p' "$S/run_one.sh"
    sed -n '/^agent_fail()/,/^}/p' "$S/run_one.sh"
    printf 'rc=0; run_agent probe /dev/null /tmp/_st_out %s || rc=$?\n' "$*"
    echo 'agent_fail probe "$rc" 2'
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

echo "[gates call site]"
# Same bug as the refuter had: `python3 _gates.py ...` bare under `set -euo pipefail` exits the
# script on a red gate, so the EXIT trap reports "exited unexpectedly with no classified
# failure" -- while the log says plainly which gate went red. A reader gets the useless half.
gates_site() {  # <rc from _gates.py> -> what the call site reported
  local W; W=$(mktemp -d)
  # the fixture must not be the file the code tees to: tee truncates it on open, and the
  # stub's cat then races against that -- a test that passes or fails by timing is worse than none
  printf '======== GATES ========\n  \342\234\205 answers\n  \342\235\214 card         exit=1\n' > "$W/fixture.out"
  { echo 'set -euo pipefail'
    echo 'say() { :; }'
    echo 'fail() { echo "$1 | $3"; exit 0; }'
    printf 'W=%s\nSKILL=%s\nPROJ=/tmp\n' "$W" "$S"
    printf 'python3() { cat "%s/fixture.out"; return %s; }\n' "$W" "$1"
    sed -n '/^# 4) gates + collect/,/^python3 "\$SKILL\/_collect.py"/p' "$S/run_one.sh"
    echo 'echo "REACHED-END"'
  } | bash
  rm -rf "$W"
}
t "a red gate is reported as a classified failure" \
  "$(gates_site 1 | grep ' | ' | cut -d'|' -f1 | tr -d ' ')" "flow"
t "the report names which gate went red" \
  "$(gates_site 1 | grep ' | ' | grep -c card)" "1"
t "green gates fall through to collect" "$(gates_site 0 | tail -1)" "REACHED-END"

# A gate that prints more than one line carrying `exit=` must not be named twice: a reader
# shown "card,card,ledger" learns less than one shown "card,ledger".
gates_multi() {
  local W; W=$(mktemp -d)
  printf '   \342\235\214 card    exit=1\n   \342\235\214 card    exit=1\n   \342\235\214 ledger  exit=1\n' > "$W/fixture.out"
  { echo 'set -euo pipefail'
    echo 'say() { :; }'
    echo 'fail() { echo "$3"; exit 0; }'
    printf 'W=%s\nSKILL=%s\nPROJ=/tmp\n' "$W" "$S"
    printf 'python3() { cat "%s/fixture.out"; return 1; }\n' "$W"
    sed -n '/^# 4) gates + collect/,/^python3 "\$SKILL\/_collect.py"/p' "$S/run_one.sh"
  } | bash | grep ' gate'
  rm -rf "$W"
}
t "a gate red on several lines is named once" \
  "$(gates_multi | grep -oE 'by the [a-z,]+ gate' | head -1)" "by the card,ledger gate"

echo "[refuter call site]"
# The harnesses above run run_agent in isolation under `set -uo pipefail`. The shipping script
# runs under `set -euo pipefail`, where a bare `cmd; rc=$?` exits before rc is ever read -- so
# proving the function returns 124 says nothing about whether the caller survives to act on it.
# Drive the call site itself, errexit on, exactly as run_one.sh has it.
refuter_site() {  # <rc run_agent returns> [card's first line] -> what the call site actually did
  local W; W=$(mktemp -d)
  # `Review:` is the shape SKILL.md's card format specifies and the one real cards carry.
  # These fixtures used `Review (advisory):`, a Validation-line shape, so the downgrade path
  # was exercised against a card that cannot occur -- which is why a sed anchored on the
  # wrong prefix passed here while doing nothing in production.
  printf '%s\n\342\232\240 a finding\n' "${2:-Review: \342\232\240 NEEDS WORK}" > "$W/card.md"
  { echo 'set -euo pipefail'
    echo 'say() { :; }'
    echo 'bash() { :; }'                       # stub out render.sh
    echo 'agent_fail() { echo "agent_fail $1 $2"; exit 0; }'
    printf 'run_agent() { return %s; }\n' "$1"
    printf 'SKILL=%s\nW=%s\n' "$S" "$W"
    echo 'REFUTER_CMD=(true)'
    defaults
    sed -n '/^  bash "\$SKILL\/render.sh" refuter/,/^  fi$/p' "$S/run_one.sh"
    echo 'grep -q "not independently refuted" "$W/card.md" && echo downgraded || echo no-downgrade'
  } | bash
  rm -rf "$W"
}
t "a refuter timeout reaches the downgrade" "$(refuter_site 124)" "downgraded"
# The card is model-generated and the downgrade is a sed anchored to one literal shape. If the
# worker bolds or indents that line the sed matches nothing, exits 0, and the independent gate
# then discards a card that was known-good -- the one case the downgrade exists to rescue.
t "a card the sed cannot match is still downgraded" \
  "$(refuter_site 124 '**Review:** \342\232\240 NEEDS WORK')" "downgraded"
t "a refuter fault reaches the triage" "$(refuter_site 1)" "agent_fail refuter 1"

echo "[refuter-timeout downgrade]"
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
printf 'NONE AVAILABLE -- the refuter did not finish within 2400s on this box\n' > "$tmp/independent.txt"

# The downgrade applies exactly the sed run_one.sh uses.
printf 'Review: \342\232\240 NEEDS WORK\n\342\232\240 a reported finding\n' > "$tmp/card.md"
printf '\nReview (not independently refuted): the refuter did not finish within 2400s\n' >> "$tmp/card.md"
rc=0; python3 "$S/triage.py" independent "$tmp/independent.txt" "$tmp/card.md" >/dev/null 2>&1 || rc=$?
t "downgraded card passes the independent gate" "$rc" "0"

# And the guard still bites: an unavailable refutation the card does not admit must stay red.
printf 'Review (advisory): \342\232\240 NEEDS WORK\n\342\232\240 a reported finding\n' > "$tmp/card.md"
rc=0; python3 "$S/triage.py" independent "$tmp/independent.txt" "$tmp/card.md" >/dev/null 2>&1 || rc=$?
t "a silent downgrade is rejected" "$rc" "1"

echo "[watchdog]"
# The watchdog is the one guard that cannot be tested by running it: `issue_comment` workflows
# only ever run from the default branch, so GitHub will not execute that job until this merges.
# Drive the shipping script against a fake API and a fake clock instead.
wd=$(python3 "$S/watchdog_test.py" 2>&1); wd_rc=$?
printf '%s
' "$wd" | grep -E '^  (✅|❌)' || true
wok=$(printf '%s
' "$wd" | grep -c '✅' || true)
wbad=$(printf '%s
' "$wd" | grep -c '❌' || true)
ok=$((ok + wok)); bad=$((bad + wbad))
if [ "$wd_rc" -ne 0 ] && [ "$wbad" -eq 0 ]; then
  why=$(printf '%s
' "$wd" | grep -m1 -E 'Error|Traceback|No such file' | sed 's/^ *//' | cut -c1-110)
  echo "  ❌ watchdog_test.py did not run — ${why:-exit $wd_rc}"; bad=$((bad + 1))
fi

echo "[queue gate]"
# Same reason as the watchdog: the gate only runs from the default branch, so GitHub will not
# execute this until it merges. Drive the shipping script against a fake API and a fixed clock.
qg=$(python3 "$S/queue_gate_test.py" 2>&1); qg_rc=$?
printf '%s\n' "$qg" | grep -E '^  (✅|❌)' || true
qok=$(printf '%s\n' "$qg" | grep -c '✅' || true)
qbad=$(printf '%s\n' "$qg" | grep -c '❌' || true)
ok=$((ok + qok)); bad=$((bad + qbad))
if [ "$qg_rc" -ne 0 ] && [ "$qbad" -eq 0 ]; then
  why=$(printf '%s\n' "$qg" | grep -m1 -E 'Error|Traceback|No such file' | sed 's/^ *//' | cut -c1-110)
  echo "  ❌ queue_gate_test.py did not run — ${why:-exit $qg_rc}"; bad=$((bad + 1))
fi

echo "[notify handoff]"
# The report job stays quiet when _notify.py says it already spoke, so that flag must mean a
# comment actually landed. _notify.py returns 0 without posting in four cases -- no status
# file, no token, a POST that threw, and a POST GitHub answered 2xx without creating a comment
# -- and claiming "notified" in any of them would trade a visible failure for a silent one.
# Two of the four need no network and are checked here; _notify_test.py drives main() over a
# fake transport for the two that do.
notified_flag() {  # <status file contents or empty> -> what _notify.py wrote to GITHUB_OUTPUT
  local w o; w=$(mktemp -d); o=$(mktemp)
  [ -n "$1" ] && printf '%s\n' "$1" > "$w/.atom-review-status"
  ( cd "$w" && GITHUB_WORKSPACE="$w" GITHUB_OUTPUT="$o" ATOM_BOT_TOKEN= GITHUB_REPOSITORY= \
      python3 "$S/_notify.py" 42 >/dev/null 2>&1 )
  local n; n=$(grep -c notified "$o" 2>/dev/null || true)   # grep -c exits 1 on zero matches
  echo "${n:-0}"
  rm -rf "$w" "$o"
}
t "no status to report claims nothing" "$(notified_flag '')" "0"
t "a report it could not send claims nothing" "$(notified_flag 'flow\tsomething broke')" "0"

echo "[lost review]"
# The other end of the watchdog: a review that started and then vanished. Same reason it cannot
# be exercised here -- the job only runs from the default branch.
lr=$(python3 "$S/lost_review_test.py" 2>&1); lr_rc=$?
printf '%s\n' "$lr" | grep -E '^  (✅|❌)' || true
lok=$(printf '%s\n' "$lr" | grep -c '✅' || true)
lbad=$(printf '%s\n' "$lr" | grep -c '❌' || true)
ok=$((ok + lok)); bad=$((bad + lbad))
if [ "$lr_rc" -ne 0 ] && [ "$lbad" -eq 0 ]; then
  why=$(printf '%s\n' "$lr" | grep -m1 -E 'Error|Traceback|No such file' | sed 's/^ *//' | cut -c1-110)
  echo "  ❌ lost_review_test.py did not run — ${why:-exit $lr_rc}"; bad=$((bad + 1))
fi

echo "[applies.txt recheck]"
# run_one.sh re-checks `git apply` on the merge-target worktree (checked out at the real BASE_SHA)
# because fetch.sh's own check ran against PROJECT_ROOT's current checkout instead. That recheck
# must not clobber a richer diagnosis fetch.sh already wrote -- PR#2705 lost fetch.sh's
# double-application explanation to the generic "needs a rebase" text this way once already.
applies_recheck() {  # <git-apply exit code> <applies.txt fetch.sh already wrote> -> final applies.txt
  local W; W=$(mktemp -d)
  mkdir -p "$W/merge-target"
  echo "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef" > "$W/merge_target.txt"
  printf '%s\n' "$2" > "$W/applies.txt"
  { echo 'set -uo pipefail'
    echo 'say() { :; }'
    printf 'W=%s\n' "$W"
    printf 'git() { return %s; }\n' "$1"
    sed -n '/^if \[ -d "\$W\/merge-target" \]; then/,/^fi$/p' "$S/run_one.sh"
    echo 'cat "$W/applies.txt"'
  } | bash 2>/dev/null
  rm -rf "$W"
}
double_app_msg="STALE: no longer applies to merge target abc -- but this PR was ALREADY
  MERGED via xyz, and abc is downstream of that merge commit. This
  is not drift needing a rebase -- it is double-application: ..."
t "recheck STALE keeps fetch.sh's double-application diagnosis" \
  "$(applies_recheck 1 "$double_app_msg" | grep -c 'double-application')" "1"
t "recheck STALE does not also write the generic rebase text over a double-application one" \
  "$(applies_recheck 1 "$double_app_msg" | grep -c 'needs a rebase,')" "0"
t "recheck STALE still writes the generic text when fetch.sh's own verdict was generic" \
  "$(applies_recheck 1 'STALE: no longer applies to merge target abc -- the PR needs a rebase,' \
     | grep -c 'needs a rebase,')" "1"
t "recheck APPLIES overwrites with the rechecked-tree message regardless" \
  "$(applies_recheck 0 "$double_app_msg" | grep -c 'rechecked on the merge-target worktree')" "1"

echo "[GLM health probe]"
# ANTHROPIC_BASE_URL promises nothing about shape. An on-box OpenAI-compatible GLM answers the
# first probe; an Anthropic-style gateway (serves /v1/messages) needs the second shape tried
# before concluding anything -- and a 404 on BOTH is a probe/shape mismatch, not proof the
# backend is dead, so it must warn and continue rather than page the model owner (class glm).
probe() {  # <1st curl http_code> <2nd curl http_code, or none> -> combined stdout+stderr
  local c1="$1" c2="${2:-000}" cnt; cnt=$(mktemp)
  { echo 'set -uo pipefail'
    echo 'say() { echo "SAY:$*"; }'
    echo 'fail() { echo "FAIL:$1:$3"; exit 5; }'
    echo 'ATOM_GLM_PROBE_TIMEOUT=1'
    echo 'ANTHROPIC_BASE_URL=http://example.invalid'
    # _code / _code2 are each captured via `$(curl ...)`, which forks a subshell -- a plain
    # counter variable bumped inside curl() would reset every call instead of advancing. A
    # file survives the fork.
    printf '_cnt=%q; _c1=%q; _c2=%q\n' "$cnt" "$c1" "$c2"
    echo 'curl() { local n; n=$(( $(cat "$_cnt") + 1 )); echo "$n" > "$_cnt"; if [ "$n" = 1 ]; then printf "%s" "$_c1"; else printf "%s" "$_c2"; fi; }'
    sed -n '/^if \[ -n "\${ANTHROPIC_BASE_URL/,/^fi$/p' "$S/run_one.sh"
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
import inspect, re, sys
sys.path.insert(0, sys.argv[1])
import triage
src = inspect.getsource(triage.derive)
emitted = set()
# hit("family-name", "A1 B2 ...") -- the rule list is the second argument, and rule ids
# are an uppercase letter run followed by digits, so the fragments a looser pattern
# picked up (IE, ule) cannot match.
for m in re.finditer(r"hit\([^)]*?,\s*.((?:[A-Z]+[0-9]+[a-z]?(?: |(?=.)))+).\)", src):
    emitted |= set(m.group(1).split())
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
# A .py under .claude/, NOT a .md: a markdown path matches INFRA on its extension alone,
# so testing with rules.md would pass with the .claude/ prefix rule removed.
# A .py under .claude/, NOT a .md: a markdown path matches INFRA on its extension alone,
# so a .md fixture would pass with the .claude/ prefix rule removed.
_skillcode='diff --git a/.claude/skills/review-pr/triage.py b/.claude/skills/review-pr/triage.py
--- a/.claude/skills/review-pr/triage.py
+++ b/.claude/skills/review-pr/triage.py
@@ -1,2 +1,3 @@
+# prose quoting tl.program_id and fp8_e8m0 and num_warps and cudaMemcpy
'
t "a skills-only diff derives no rules" "$(_fams2 "$_skillcode")" "infra-only"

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
  "$(d=$(mktemp -d)
     printf 'diff --git a/%s b/%s\n--- a/%s\n+++ b/%s\n@@ -1,1 +1,2 @@\n+    os.environ.setdefault("ARCH", "gfx950")\n' \
       "$_hi" "$_hi" "$_hi" "$_hi" > "$d/pr.diff"
     python3 "$S/triage.py" rules "$d/pr.diff" > "$d/rules.txt" 2>/dev/null
     python3 "$S/triage.py" expand "$d/rules.txt" "$S/rules.md" 2>/dev/null | grep -c '^\*\*J1 — ')" "1"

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

# Measuring the diff is not enough: the card has to SAY it. ATOM#3034's card carried the
# coverage line and ATOM#2762's did not -- same worker, same instruction -- and the one
# that dropped it was the 47-file diff where "a sample, not a sweep" mattered most. So the
# card gate enforces it against what Step 1 measured, including the softening case: a card
# that reports a BEYOND ONE PASS diff as an ordinary one is worse than omitting the line.
_cov_gate() {  # <rules.txt coverage line> <card coverage line or -> problem kind or ok
  python3 -c '
import sys, tempfile, pathlib
sys.path.insert(0, sys.argv[1]); import triage
d = tempfile.mkdtemp()
pathlib.Path(d, "rules.txt").write_text("  files=9\n" + sys.argv[2] + "\n")
card = "## T\n\nReview: OK\n" + ("" if sys.argv[3] == "-" else sys.argv[3] + "\n")
p = triage._check_coverage_line(card, d)
print(p[0][0] if p else "ok")' "$S" "$1" "$2"
}
_BIG="  coverage: BEYOND ONE PASS -- 47 files (no ATOM PR merged in the last 40 exceeded 19)"
_SMALL="  coverage: 5 files / 49 added lines -- within one review pass"
t "a card that drops the coverage line is refused" "$(_cov_gate "$_BIG" -)" "MISSING-COVERAGE"
t "a card that softens BEYOND ONE PASS is refused" \
  "$(_cov_gate "$_BIG" 'Coverage: 47 files / 16647 added lines')" "SOFTENED-COVERAGE"
t "a card carrying the measured coverage passes" \
  "$(_cov_gate "$_SMALL" 'Coverage: 5 files / 49 added lines -- within one review pass')" "ok"
# The label alone, with nothing after the colon, is not a verdict.
t "a coverage label with nothing after it is refused" \
  "$(_cov_gate "$_SMALL" 'Coverage:')" "EMPTY-COVERAGE"
# SKILL.md forbids rule codes in output; the gate parsed a leading one as a claim, so
# the instruction and the gate disagreed and ATOM#3481 shipped a finding opening `A5:`.
_card_kinds() {  # <card text> [verdicts] [diff] -> the problem kinds the card gate raises
  python3 -c '
import sys; sys.path.insert(0, sys.argv[1]); import triage
_, probs = triage.audit_card(sys.argv[2], sys.argv[3], "", "", sys.argv[4], "")
print(" ".join(sorted({k for k, _, _ in probs})))' "$S" "$1" "${2:-}" "${3:-}"
}
t "a finding opening with a rule code is refused" \
  "$(_card_kinds '## T

**what**

Review: OK
Validation (deterministic): N/A -- no runtime surface changed

⚠️ A5: planner.rs:108 charges the prompt only when req.stream. **Author must** say so.' | grep -c RULE-CODE-IN-CARD)" "1"
t "the same finding without the rule code is not" \
  "$(_card_kinds '## T

**what**

Review: OK
Validation (deterministic): N/A -- no runtime surface changed

⚠️ planner.rs:108 charges the prompt only when req.stream. **Author must** say so.' | grep -c RULE-CODE-IN-CARD)" "0"
# `FP8:`, `TP8:`, `MI300:` and `V4:` share the rule-id shape and are ordinary ways to open
# a finding here. Refusing those would be a false positive carrying a nonsense message.
t "a rule code behind emphasis is still a rule code" \
  "$(_card_kinds '## T

**what**

Review: OK

⚠️ **A5:** planner.rs:108 charges the prompt only when req.stream. **Author must** say so.' | grep -c RULE-CODE-IN-CARD)" "1"
t "an ordinary FP8: opening is not a rule code" \
  "$(_card_kinds '## T

**what**

Review: OK

⚠️ FP8: minimax_m3/config.py:39 still refuses the connector. **Author must** fix the text.' | grep -c RULE-CODE-IN-CARD)" "0"
# triage's CITATION did not cover .rs/.toml while _publish anchors them, so a Rust finding
# had no path-based way to claim its FIRE and the rule id was the only one left.
# The three cases above pass no verdicts, so they never exercised what happens when a
# FIRE is on the ledger. These do.
_V_PATH="A5 FIRE -- planner.rs:108 charges only on req.stream"
_V_NOPATH="A5 FIRE -- the prefill charge is skipped for non-streaming placements"
_DIFF="diff --git a/atom/mesh/src/routers/planner.rs b/atom/mesh/src/routers/planner.rs"
_CARD_ID='## T

**what**

Review: OK
Validation (deterministic): N/A -- no runtime surface changed

⚠️ A5: planner.rs:108 charges the prompt only when req.stream. **Author must** say so.'
_CARD_PATH='## T

**what**

Review: OK
Validation (deterministic): N/A -- no runtime surface changed

⚠️ planner.rs:108 charges the prompt only when req.stream. **Author must** say so.'
t "an A5: card against an A5 FIRE is refused for the id, not for tracing" \
  "$(_card_kinds "$_CARD_ID" "$_V_PATH" "$_DIFF")" "RULE-CODE-IN-CARD"
t "the same card without the id traces by path" \
  "$(_card_kinds "$_CARD_PATH" "$_V_PATH" "$_DIFF")" ""
# Many of the 54 ids also appear under atom/ as ordinary words: B1..B7 are the
# KV-offload chunk groups, C1..C3 the MTP4 rows and deepseek_v4's capture topology,
# T1 and D11 label obligations in atom/mesh/tests/*.rs, and there are more. (C4 belongs
# to that topology too and is not an id at all.) No number here on purpose -- see
# _diff_vocabulary: four were written during review and all four were wrong. No
# shape separates `B1` the rule from `B1` the chunk group, so the diff decides. Refusing a
# lawful finding is fatal -- the way out is an untrue `-- not reported:` -- while
# shipping an id-led line is cosmetic, so a word the PR uses itself is not read as an id.
_DIFF_B1='diff --git a/atom/kv_transfer/offload/README.md b/atom/kv_transfer/offload/README.md
--- a/atom/kv_transfer/offload/README.md
+++ b/atom/kv_transfer/offload/README.md
@@ -1084,2 +1084,2 @@
-SAVE chunk staging is tail-to-head. For B1-B8 the order is B7-B8, B5-B6, B3-B4, B1-B2.
+SAVE chunk staging is tail-to-head. For B1-B8 the new order is B7-B8, B5-B6, B1-B2.'
_CARD_B1='## T

**what**

Review: OK
Validation (deterministic): N/A -- no runtime surface changed

⚠️ B1-B2 stage before B3-B4, breaking the tail-to-head order. **Author must** fix it.'
t "a finding using a word the diff uses is not read as a rule id" \
  "$(_card_kinds "$_CARD_B1" "" "$_DIFF_B1" | grep -c RULE-CODE-IN-CARD)" "0"
# And the exclusion that keeps this from switching the gate off: rules.md names every
# id, so a PR touching the skill -- this one does -- would put all 54 in the vocabulary.
# .claude/ contributes nothing, in exactly the reviews most likely to exercise the gate.
_DIFF_SKILL='diff --git a/.claude/skills/review-pr/rules.md b/.claude/skills/review-pr/rules.md
--- a/.claude/skills/review-pr/rules.md
+++ b/.claude/skills/review-pr/rules.md
@@ -1,1 +1,1 @@
-| B1 | Silent bypass | x |
+| B1 | Silent bypass, reworded | x |'
t "but a diff that only touches the skill contributes no vocabulary" \
  "$(python3 -c '
import sys; sys.path.insert(0, sys.argv[1]); import triage
print(len(triage._diff_vocabulary(sys.argv[2])))' "$S" "$_DIFF_SKILL")" "0"
t "so a rule-id card is still refused when the skill is what changed" \
  "$(_card_kinds "$_CARD_ID" "$_V_PATH" "$_DIFF_SKILL" | grep -c RULE-CODE-IN-CARD)" "1"
# Before any of this, such a FIRE had no legal card at all: name the id and the
# no-rule-codes gate refuses it, drop the id and UNREPORTED-FIRE fires, and both are
# fatal -- the only way out was an untrue `-- not reported:`.
# A path-less FIRE is claimed by a symbol its own reason backticked, and by nothing else.
# The shape-based version this replaces lost a round of review five times running -- one
# shared word, lower-casing, GEMM/BF16, then FP32/MI355X/num_tokens -- because no shape
# separates a name from this codebase's vocabulary.
t "a path-less FIRE is claimed by a backticked symbol from its reason" \
  "$(_card_kinds '## T

**what**

Review: OK
Validation (deterministic): N/A -- no runtime surface changed

⚠️ foo.py:3 has no guard on the index. **Author must** add one.
📝 kv_scale is dropped on reload. **Author must** recompute it.' \
     "A5 FIRE -- foo.py:3 guard missing
B1 FIRE -- \`kv_scale\` dropped on reload" \
     "diff --git a/foo.py b/foo.py")" ""
# ...named on identifier boundaries. As a plain substring a two-character symbol finds
# itself everywhere: `tp` inside "output", `kv` inside "kv_cache", `ep` inside "step".
t "a symbol inside a longer word does not claim its FIRE" \
  "$(_card_kinds '## T

**what**

Review: OK
Validation (deterministic): N/A -- no runtime surface changed

⚠️ foo.py:3 output tuned config missing. **Author must** add one.' \
     "A5 FIRE -- foo.py:3 tuned config missing
B1 FIRE -- \`tp\` is off by one" \
     "diff --git a/foo.py b/foo.py" | grep -c UNREPORTED-FIRE)" "1"
t "nor does one inside a longer identifier" \
  "$(_card_kinds '## T

**what**

Review: OK
Validation (deterministic): N/A -- no runtime surface changed

⚠️ foo.py:3 guard missing. **Author must** add one.
📝 kv_cache is resized late. **Author must** fix it.' \
     "A5 FIRE -- foo.py:3 guard missing
B1 FIRE -- \`kv\` dropped on reload" \
     "diff --git a/foo.py b/foo.py" | grep -c UNREPORTED-FIRE)" "1"
# A symbol end that is punctuation needs no word boundary. Requiring one before `.cuda()`
# rejects `x.cuda()` because the preceding `x` is a word character.
t "a punctuation-led symbol can be named as part of an expression" \
  "$(_card_kinds '## T

**what**

Review: OK
Validation (deterministic): N/A -- no runtime surface changed

📝 x.cuda() runs before set_device. **Author must** move it.' \
     "B1 FIRE -- \`.cuda()\` runs before set_device" \
     "diff --git a/foo.py b/foo.py")" ""
# ...but punctuation ON ITS OWN names nothing, and no boundary can be put around it:
# a reason backticking `==` was claimed by any finding with `==` anywhere in it, so the
# UNREPORTED-FIRE that forces that rule onto the card never fired.
t "a reason backticking only punctuation is not claimed by an unrelated finding" \
  "$(_card_kinds '## T

**what**

Review: OK
Validation (deterministic): N/A -- no runtime surface changed

⚠️ foo.py:3 the tuned config lookup uses == on floats. **Author must** use isclose.' \
     "B1 FIRE -- the \`==\` check silently equates None and 0" \
     "diff --git a/foo.py b/foo.py" | grep -c UNREPORTED-FIRE)" "1"
# Without backticks the reason offers no handle, whatever its words look like. FP32,
# MI355X, GSM8K, num_tokens and head_dim all used to pass as names.
t "a reason that backticks nothing is not claimed by look-alike words" \
  "$(_card_kinds '## T

**what**

Review: OK
Validation (deterministic): N/A -- no runtime surface changed

⚠️ foo.py:3 FP32 num_tokens tuned config missing. **Author must** add one.' \
     "A5 FIRE -- foo.py:3 tuned config missing
B1 FIRE -- FP32 output cast drops num_tokens per-token scale" \
     "diff --git a/foo.py b/foo.py" | grep -c UNREPORTED-FIRE)" "1"
# And a card that does not name the symbol does not claim it either.
t "an unrelated finding does not claim a backticked FIRE" \
  "$(_card_kinds '## T

**what**

Review: OK
Validation (deterministic): N/A -- no runtime surface changed

⚠️ foo.py:3 has no guard on the index. **Author must** add one.' \
     "A5 FIRE -- foo.py:3 guard missing
B1 FIRE -- \`kv_scale\` dropped on reload" \
     "diff --git a/foo.py b/foo.py" | grep -c UNREPORTED-FIRE)" "1"
# Matched as the reason spelled it: the backticks were the author's choice of spelling.
t "a symbol is matched as it was written" \
  "$(_card_kinds '## T

**what**

Review: OK
Validation (deterministic): N/A -- no runtime surface changed

⚠️ foo.py:3 has no guard on the index. **Author must** add one.
📝 KV_SCALE is dropped on reload. **Author must** recompute it.' \
     "A5 FIRE -- foo.py:3 guard missing
B1 FIRE -- \`kv_scale\` dropped on reload" \
     "diff --git a/foo.py b/foo.py" | grep -c UNREPORTED-FIRE)" "1"
# SKILL.md:111-113 notes that ids such as HK3 are not emitted by the current deriver;
# HK3 is therefore UNREACHABLE_BY_DESIGN rather than ALL_RULES, but must still be refused.
# `_publish.first_clause` strips the `[verified]` tag before publishing, so anything the
# tag or the emphasis hides still reaches the reader as an id-led line. ATOM#3481 used
# bold. Main refused none of these.
_head_forms() {  # -> how many of the decorated forms are refused
  python3 -c '
import sys; sys.path.insert(0, sys.argv[1]); import triage
forms = ["**[verified] B1:** x", "**[verified]** B1: x", "`[verified]` B1: x",
         "[verified] [B1] x", "[verified] (B1): x", "A5/B1: x", "D4 - x",
         "D4 violation in the quant path", "HK3 bug fix without test",
         "B1 (silent bypass): x", "[B1/B2] x", "B1 The condition is wrong",
         "B1 `foo.py:3` drops it", "B1.", "B1 = broken", "B1 → broken",
         "B1+D4:", "B1 FIRE:", "`foo.py:3`: A5: broken",
         "foo.py:3 A5: broken", "foo.py:3 (A5)", "[verified, A5] broken",
         "atom/foo.py:563-569 A5: broken", "`atom/foo.py:563`, A5: broken",
         "foo.py:563 — A5: broken", "foo.py:3. A5: guard missing",
         "foo.py:3 - A5: broken"]
print(sum(1 for f in forms if triage._rule_head(f)))' "$S"
}
t "a rule id hidden behind decoration or a citation is still refused" "$(_head_forms)" "27"
_head_passes() {  # -> how many ordinary openings are left alone
  python3 -c '
import sys; sys.path.insert(0, sys.argv[1]); import triage
forms = ["FP8: x", "MI300: x", "[verified] x.py:1 drops it", "The caller must hold it",
         "[inferred] planner.rs:108 charges only on req.stream",
         "FP8 scale is wrong", "MI300 support is missing",
         "foo.py:3 — the E2E path never runs", "foo.py:3-5 TP8 is off by one",
         # Many ids are words this codebase uses itself, not rule codes: the KV-offload
         # chunk groups (offload/README.md:1084), the MTP4 rows
         # (glm52/mono/kernels/op.py:131), the deepseek_v4 capture topology
         # (mono/session.py), T1 and D11 in mesh/tests/*.rs. No number here on
         # purpose -- see _diff_vocabulary.
         # A finding that cites a file and then says "C1/C2 rows
         # are swapped" is lawful, and refusing it is fatal -- the only way out is an
         # untrue "-- not reported:". Past the citation only the colon form is read.
         # That is a trade, not a clean line: first_clause drops the citation either
         # way, so "planner.rs:108 A5 charges only on req.stream" still publishes as
         # "A5 charges only ...", and this gate passes it. Refusing the no-colon form
         # would take the lawful sentences below with it whenever the diff does not
         # itself use the word. A refusal is fatal and an id-led index line is
         # cosmetic, so the cosmetic one is the one left open.
         "kv_transfer/offload/README.md:1084, B1-B2 stage before B3-B4",
         "glm52/mono/kernels/op.py:131 — C1/C2 rows for MTP4 are swapped",
         "mono/session.py:1527 C3 buffers are updated under the C4 capture key",
         # the same two separators, with no colon after them: nothing lawful is lost
         "README.md:1084. B1-B2 stage before B3-B4",
         "README.md:1084 - B1-B2 stage before B3-B4"]
print(sum(1 for f in forms if triage._rule_head(f) is None))' "$S"
}
t "and an ordinary opening is left alone" "$(_head_passes)" "14"
# Four different counts of "how many ids are also ATOM words" were written into these
# comments during review -- eleven, ten, nineteen, twenty-two -- and every one was
# wrong, because the answer moves with the tree and with which file extensions the
# counter happened to grep. Each was fixed in one copy and left standing in another.
# Prose cannot hold this; a gate can. No comment states such a count.
t "no comment states a count of the ids that are also ATOM words" \
  "$(grep -ciE '[0-9]+ of the 54|(ten|eleven|nineteen|twenty[- ]two) of the 54' \
       "$S/triage.py" "$S/selftest.sh" | awk -F: '{n+=$2} END{print n+0}')" "0"
# One shared 4-letter word was far too loose. SKILL.md mandates "**Author must**" on
# every finding, so `must` alone let any finding claim any path-less FIRE whose reason
# used it -- silencing the UNREPORTED-FIRE that should have fired for the other rule.
# rules.md taught the shape the gate now withholds: ~50 `→ ⚠️ A1:` templates reach the
# worker through `expand`, so the model was being shown the opening it would be refused
# for. Refusing the output while the examples teach it is the same instruction/gate
# disagreement this PR is about, one level up.
# The template rewrite stripped the only `HKn` from each Housekeeping row, and
# `expand_rules` finds those rows by that id -- so any diff deriving an HK rule got
# MISSING-RULE-TEXT, rc 1, and fetch.sh aborted the whole review. A `.sh` file, a
# `# TODO`, an `ATOM_` env var or three top-level dirs is enough to trigger it, which
# includes this PR. The ids live in the Check column now, where expand reads them and no
# card ever quotes them.
t "a diff deriving housekeeping rules still expands" \
  "$(d=$(mktemp -d)
     printf 'diff --git a/x.sh b/x.sh\n--- a/x.sh\n+++ b/x.sh\n@@ -0,0 +1,2 @@\n+# TODO fix\n+export ATOM_FOO=1\n' > "$d/pr.diff"
     python3 "$S/triage.py" rules "$d/pr.diff" > "$d/rules.txt" 2>/dev/null
     grep -qE 'HK[0-9]' "$d/rules.txt" || { echo NO-HK-DERIVED; exit; }
     python3 "$S/triage.py" expand "$d/rules.txt" "$S/rules.md" >/dev/null 2>&1
     echo $?)" "0"
t "no rule template opens with an internal rule id" \
  "$(python3 -c '
import re, sys, pathlib
sys.path.insert(0, sys.argv[1]); import triage
s = pathlib.Path(sys.argv[1], "rules.md").read_text()
print(len([m for m in re.findall(r"[\u26a0\ufe0f\U0001f4dd\U0001f534/]+\s*([A-Z]+\d+[a-z]?)[-\w\[\]]*\s*:", s)
           if m in triage.REFUSED_IDS]))' "$S")" "0"
# A verdict writes the path it found; SKILL.md's own good examples write the basename.
# Matching the verdict's exact string meant the form the skill teaches could not claim
# the FIRE it was reporting.
t "the basename form SKILL.md teaches can claim a path FIRE" \
  "$(_card_kinds '## T

**what**

Review: OK
Validation (deterministic): N/A -- no runtime surface changed

⚠️ x.py:1 drops the scale. **Author must** keep it.' \
     "A5 FIRE -- atom/models/x.py:1 drops the scale" \
     "diff --git a/atom/models/x.py b/atom/models/x.py")" ""
# ...on a segment boundary. A bare endswith would let `scale.py` answer for
# `atom/models/kv_scale.py`, which is a different file whose name merely ends the same way.
t "a file whose name merely ends the same way does not" \
  "$(_card_kinds '## T

**what**

Review: OK
Validation (deterministic): N/A -- no runtime surface changed

⚠️ scale.py:1 drops it. **Author must** keep it.' \
     "A5 FIRE -- atom/models/kv_scale.py:1 drops the scale" \
     "diff --git a/scale.py b/scale.py" | grep -c UNREPORTED-FIRE)" "1"
t "a same-named file elsewhere does not" \
  "$(_card_kinds '## T

**what**

Review: OK
Validation (deterministic): N/A -- no runtime surface changed

⚠️ other/x.py:1 drops the scale. **Author must** keep it.' \
     "A5 FIRE -- atom/models/x.py:1 drops the scale" \
     "diff --git a/other/x.py b/other/x.py" | grep -c UNREPORTED-FIRE)" "1"
t "an id rules.md names but never derives is refused too" \
  "$(_card_kinds '## T

**what**

Review: OK
Validation (deterministic): N/A -- no runtime surface changed

📝 HK3: foo.py:3 has no integration test. **Author must** add one.' \
     "" "diff --git a/foo.py b/foo.py" | grep -c RULE-CODE-IN-CARD)" "1"
t "and naming its id instead is still refused, not silently accepted" \
  "$(_card_kinds "$_CARD_ID" "$_V_NOPATH" "$_DIFF")" "RULE-CODE-IN-CARD"
t "a backticked rule id is a rule id" \
  "$(_card_kinds '## T

**what**

Review: OK
Validation (deterministic): N/A -- no runtime surface changed

⚠️ `A5`: planner.rs:108 charges only on req.stream. **Author must** say so.' "$_V_PATH" "$_DIFF")" "RULE-CODE-IN-CARD"

# The in-card scan kept its own extension list; a Rust-only finding read as citing
# nothing and skipped UNANCHORED and UNBACKED both. Drive it through audit_card, not
# just the regex.
# The guard runs before both readers, so a non-rule id cannot claim a FIRE either. A
# ledger line like `FP8 FIRE` is malformed; letting `FP8:` on the card answer it would
# hide that instead of reporting it. The reason cites no path and shares no words with
# the card, so the id is the only claim the guard could let through.
# RULE-CODE-IN-CARD is about how a finding is written, not whether it traces; the
# summary counted it under "findings cannot be traced", which misnames it. The sentence
# only exists on the CLI path, so drive that.
_card_summary() {  # -> the CARD NOT NAILED DOWN sentence
  d=$(mktemp -d)
  printf '%s\n' "$1" > "$d/card.md"
  printf '%s\n' "$2" > "$d/verdicts.txt"
  : > "$d/empty.txt"
  printf 'diff --git a/p/planner.rs b/p/planner.rs\n' > "$d/pr.diff"
  python3 "$S/triage.py" card "$d/card.md" "$d/verdicts.txt" "$d/empty.txt" \
          "$d/empty.txt" "$d/pr.diff" "$d/empty.txt" 2>&1 | grep "NAILED DOWN" || true
}
t "the summary does not call a rule code an untraceable finding" \
  "$(_card_summary '## T

**what**

Review: OK
Validation (deterministic): N/A -- no runtime surface changed

⚠️ A5: planner.rs:108 charges only on req.stream. **Author must** say so.' \
    'A5 FIRE -- planner.rs:108 charges only on req.stream' | grep -c 'cannot be traced')" "0"
# ...and says something rather than printing a bare `CARD NOT NAILED DOWN: `. The check
# above passes on an empty line, and on a crash.
t "and names the rule code instead of saying nothing" \
  "$(_card_summary '## T

**what**

Review: OK
Validation (deterministic): N/A -- no runtime surface changed

⚠️ A5: planner.rs:108 charges only on req.stream. **Author must** say so.' \
    'A5 FIRE -- planner.rs:108 charges only on req.stream' | grep -c 'ship an internal rule id')" "1"
t "a non-rule id cannot claim a FIRE" \
  "$(_card_kinds '## T

**what**

Review: OK
Validation (deterministic): N/A -- no runtime surface changed

⚠️ FP8: planner.rs:108 charges only on req.stream. **Author must** say so.' \
     "FP8 FIRE -- quantised buffers lose their alignment guarantee" \
     "diff --git a/atom/mesh/src/routers/planner.rs b/atom/mesh/src/routers/planner.rs" \
   | grep -c UNREPORTED-FIRE)" "1"
t "a Rust-only finding is checked against the diff like any other" \
  "$(_card_kinds '## T

**what**

Review: OK
Validation (deterministic): N/A -- no runtime surface changed

⚠️ worker.rs:1007 charges before releasing. **Author must** assert instead.' \
     "A5 FIRE -- worker.rs:1007 charges before releasing" \
     "diff --git a/atom/mesh/src/core/other.rs b/atom/mesh/src/core/other.rs")" \
  "UNANCHORED-FINDING"
t "and passes once the diff touches it" \
  "$(_card_kinds '## T

**what**

Review: OK
Validation (deterministic): N/A -- no runtime surface changed

⚠️ worker.rs:1007 charges before releasing. **Author must** assert instead.' \
     "A5 FIRE -- worker.rs:1007 charges before releasing" \
     "diff --git a/atom/mesh/src/core/worker.rs b/atom/mesh/src/core/worker.rs")" ""
t "a Rust citation is a citation" \
  "$(python3 -c '
import sys; sys.path.insert(0, sys.argv[1]); import triage
print(bool(triage.CITATION.findall("lookup.rs:185")) and bool(triage.CITATION.findall("x.toml:3")))' "$S")" "True"

# Only two of check_prompts.py's checks are drift. run_one reported every
# refusal as "prompts drifted" and sent the output that named the real one to /dev/null,
# so the owner was told to regenerate files that were fine. aiter#8255's review aborted
# that way on 2026-11-19 against prompts that matched SKILL.md verbatim.
_flow_msg() {  # <python snippet that makes check_prompts fail> -> what run_one would say
  r=$(mktemp -d); d="$r/.claude/skills/review-pr"
  mkdir -p "$d" "$r/.github/workflows"
  cp -r "$S"/. "$d/" 2>/dev/null
  cp "$S/../../../.github/workflows/atom-review-bot.yml" "$r/.github/workflows/" 2>/dev/null
  python3 -c "$1" "$d"
  # The block run here is extracted from run_one.sh, not a copy of it: a test that
  # reimplements the thing it guards passes whatever run_one.sh does.
  blk=$(sed -n '/# >>> prompt-gate/,/# <<< prompt-gate/p' "$S/run_one.sh")
  # run_one.sh is `set -euo pipefail`; a harness without it is a different shell, and the
  # difference is load-bearing here (a grep that matches nothing aborts the script).
  SKILL="$d" bash -c "set -euo pipefail
fail(){ printf '%s\n' \"\$3\"; exit \"\$2\"; }
$blk" 2>/dev/null
  rm -rf "$r"
}
# These stand-ins model an early crash, before any ❌ was printed. An empty reason is the
# very thing this block exists to remove, so it falls back to the last output line.
_flow_raw() {  # <python body for a stand-in check_prompts> -> what run_one would say
  d=$(mktemp -d); printf '%s\n' "$1" > "$d/check_prompts.py"
  blk=$(sed -n '/# >>> prompt-gate/,/# <<< prompt-gate/p' "$S/run_one.sh")
  # run_one.sh is `set -euo pipefail`; a harness without it is a different shell, and the
  # difference is load-bearing here (a grep that matches nothing aborts the script).
  # The block's headline behaviour is the dump: it keeps check_prompts' output instead of
  # discarding it. A harness that sends stderr to /dev/null cannot see that, so deleting
  # the dump kept the suite green. FLOW_ERR makes it readable without a third harness --
  # the pin test above counts the harnesses by their `set -euo pipefail` line.
  SKILL="$d" bash -c "set -euo pipefail
fail(){ printf '%s\n' \"\$3\"; exit \"\$2\"; }
$blk" 2>"${FLOW_ERR:-/dev/null}"
  rm -rf "$d"
}
# The two harnesses above hand-copy run_one.sh's shell options. If run_one gains or loses
# one, they silently go on testing a shell that no longer exists -- which is how the grep
# abort above survived a green suite. Pin them to the real line.
t "the harness runs the block under run_one's own shell options" \
  "$(grep -c '^set -euo pipefail$' "$S/run_one.sh")$(grep -c 'bash -c "set -euo pipefail$' "$S/selftest.sh")" "12"

t "a crash with a message reports the message" \
  "$(_flow_raw 'import sys
print("Traceback: boom", file=sys.stderr)
raise SystemExit(1)' | grep -c 'Traceback: boom')" "1"
t "and a crash with no output still says something" \
  "$(_flow_raw 'raise SystemExit(7)' | grep -c 'run it by hand')" "1"
# The two halves of the headline behaviour: the notice quotes at most the first three ❌,
# and the whole output -- context lines and the ❌ past the third included -- is kept on
# stderr instead of going to /dev/null. Neither was covered, so deleting the dump or
# narrowing `grep -m3` to `-m1` left the suite green.
_FOUR_BAD='print("check_prompts: 14 checks")
print("❌ one")
print("❌ two")
print("❌ three")
print("❌ four")
raise SystemExit(1)'
_flow_err=$(mktemp)
t "the notice quotes the first three ❌ lines" \
  "$(FLOW_ERR="$_flow_err" _flow_raw "$_FOUR_BAD")" \
  "check_prompts.py refused: ❌ one;❌ two;❌ three"
t "and the output the notice dropped is kept on stderr" \
  "$(grep -c -e 'check_prompts: 14 checks' -e '❌ four' "$_flow_err")" "2"
rm -f "$_flow_err"
# preflight.sh carries a hand-copy of that fallback, and an owner runs preflight when
# paged -- the one moment the reason has to be there. It had no coverage at all, so the
# empty reason this change removes could come back in the copy while run_one's original
# stayed pinned by the cases above. Same treatment: extracted between its own markers and
# run, never reimplemented here.
_pf_gate() {  # <python body for a stand-in check_prompts> -> what preflight would print
  d=$(mktemp -d); printf '%s\n' "$1" > "$d/check_prompts.py"
  blk=$(sed -n '/# >>> preflight-prompt-gate/,/# <<< preflight-prompt-gate/p' "$S/preflight.sh")
  # preflight.sh is `set -uo pipefail` -- NOT -e, unlike run_one. The difference is the
  # whole point of extracting rather than copying: pipefail is what makes the no-match
  # grep fail, and the absence of -e is what keeps the script alive to use the fallback.
  S="$d" ok=0 bad=0 bash -c "set -uo pipefail
$blk" 2>/dev/null
  rm -rf "$d"
}
t "preflight says something when check_prompts prints nothing" \
  "$(_pf_gate 'raise SystemExit(7)' | grep -c 'no output; run it by hand')" "1"
t "and preflight names the check that actually refused" \
  "$(_pf_gate 'print("\u274c ATOM_RUN_BUDGET=9300s does not fit the review job'"'"'s 9000s cap")
raise SystemExit(1)' | awk '/ATOM_RUN_BUDGET=9300s/{n++} tolower($0)~/drift/{d++} END{print n+0 ":" d+0}')" "1:0"
# The harness above hand-copies preflight's shell options, as the two run_one harnesses do
# for run_one's. Pin it to the real line for the same reason.
t "the preflight harness runs under preflight's own shell options" \
  "$(grep -c '^set -uo pipefail$' "$S/preflight.sh")$(grep -c 'bash -c "set -uo pipefail$' "$S/selftest.sh")" "11"
t "a drifted prompt is reported as drift" \
  "$(_flow_msg '
import pathlib,sys
p = pathlib.Path(sys.argv[1], "prompts/worker.md")
p.write_text(p.read_text().replace("**Output rules (strictly enforced):**", "**Output rules:**", 1))
' | grep -c DRIFTED)" "1"
t "and a refusal that is not drift is not called drift" \
  "$(_flow_msg '
import pathlib,sys
p = pathlib.Path(sys.argv[1], "check_prompts.py")
p.write_text(p.read_text().replace("def check_fail_classes():",
    "def check_fail_classes():\n    print(\"\\u274c run budget fits the job cap: FORCED\"); return 1\n    # o", 1))
' | awk '/refused: ❌ run budget fits the job cap: FORCED/{n++} tolower($0)~/drift/{d++} END{print n+0 ":" d+0}')" "1:0"

# `[diff-too-large]` (GitHub refusing a diff over 20000 lines) writes no coverage line,
# so the card has to supply one and it has to say BEYOND ONE PASS.
_cov_raw() {  # <full rules.txt, or MISSING> <card coverage line or -> problem kind or ok
  python3 -c '
import sys, tempfile, pathlib
sys.path.insert(0, sys.argv[1]); import triage
d = tempfile.mkdtemp()
if sys.argv[2] != "MISSING":
    pathlib.Path(d, "rules.txt").write_text(sys.argv[2] + "\n")
card = "## T\n\nReview: OK\n" + ("" if sys.argv[3] == "-" else sys.argv[3] + "\n")
p = triage._check_coverage_line(card, d)
print(p[0][0] if p else "ok")' "$S" "$1" "$2"
}
# An unreadable or ruleless rules.txt is NOT this gate's job: the ledger gate (Step 1b,
# SKILL.md:380) runs first and exits non-zero on both, so the review never reaches the
# card gate. Asserted here rather than assumed -- deleting a check is only safe while the
# check that replaces it is the one being measured.
_ledger_rc() {  # <rules.txt content, or MISSING> -> exit code of the ledger gate
  d=$(mktemp -d)
  [ "$1" = MISSING ] || printf '%s\n' "$1" > "$d/rules.txt"
  : > "$d/verdicts.txt"
  python3 "$S/triage.py" ledger "$d/rules.txt" "$d/verdicts.txt" >/dev/null 2>&1
  rc=$?
  rm -rf "$d"
  echo $rc
}
t "a missing rules.txt is refused by the ledger gate, before this one" \
  "$(_ledger_rc MISSING)" "1"
t "a rules.txt that is not Step 1 output is refused by the ledger gate" \
  "$(_ledger_rc 'some other file entirely')" "1"
t "and the card gate stays out of it" \
  "$(_cov_raw MISSING -)" "ok"
t "a diff GitHub refused to serve still owes the reader a coverage line" \
  "$(_cov_raw '    [diff-too-large        ] A1 A2' -)" "MISSING-COVERAGE"
t "a diff GitHub refused to serve passes once the card says it is partial" \
  "$(_cov_raw '    [diff-too-large        ] A1 A2' 'Coverage: BEYOND ONE PASS -- GitHub refused the diff')" "ok"
# ...but only if it says the right thing: a present coverage line is not enough, it has
# to carry the verdict.
t "a diff GitHub refused to serve may not be called ordinary" \
  "$(_cov_raw '    [diff-too-large        ] A1 A2' 'Coverage: 3 files / 20 added lines -- within one review pass')" \
  "SOFTENED-COVERAGE"
# And it may not claim a measurement that does not exist: with `[diff-too-large]` the
# rule is policy, so the message must not open "Step 1 measured this diff".
_cov_why() {  # <full rules.txt> <card coverage line> -> the problem's reason text
  python3 -c '
import sys, tempfile, pathlib
sys.path.insert(0, sys.argv[1]); import triage
d = tempfile.mkdtemp()
pathlib.Path(d, "rules.txt").write_text(sys.argv[2] + "\n")
p = triage._check_coverage_line("## T\n\nReview: OK\n" + sys.argv[3] + "\n", d)
print(p[0][2] if p else "ok")' "$S" "$1" "$2"
}
t "a refused diff is not described as measured" \
  "$(_cov_why '    [diff-too-large        ] A1 A2' 'Coverage: 3 files -- within one review pass' \
     | grep -c 'Step 1 measured')" "0"
t "a measured BEYOND ONE PASS diff still says so" \
  "$(_cov_why "$_BIG" 'Coverage: 47 files / 16647 added lines' | grep -c 'Step 1 measured')" "1"
# Same for the MISSING branch, which the SOFTENED fix did not cover: a refused diff has
# no measurement there either, and nothing was checking its wording.
t "a refused diff with no coverage line is not described as measured" \
  "$(_cov_why '    [diff-too-large        ] A1 A2' 'Review: OK' | grep -c 'measured')" "0"
t "MISSING names what it could not find" \
  "$(_cov_raw '    [diff-too-large        ] A1 A2' - >/dev/null; \
     python3 -c '
import sys, tempfile, pathlib
sys.path.insert(0, sys.argv[1]); import triage
d = tempfile.mkdtemp()
pathlib.Path(d, "rules.txt").write_text("    [diff-too-large        ] A1 A2\n")
print(len(triage._check_coverage_line("## T\n\nReview: OK\n", d)[0][1]) > 0)' "$S")" "True"
# A real measurement outranks the policy: `[diff-too-large]` alongside a coverage line
# must compare against the line, not fall back to the refusal rule.
t "a measured line outranks the diff-too-large policy" \
  "$(_cov_raw '  coverage: 5 files / 49 added lines -- within one review pass
    [diff-too-large        ] A1 A2' 'Coverage: 5 files / 49 added lines -- within one review pass')" "ok"
t "an underivable diff has nothing to compare and stays silent" \
  "$(_cov_raw '    [underivable           ] A1 A2' -)" "ok"
t "a failed derivation has nothing to compare and stays silent" \
  "$(_cov_raw '    [derivation-failed     ] A1 A2' -)" "ok"

# The pollution case needs REAL skill prose, not a one-line stand-in: a synthetic hunk
# trips no family and the test passes with the filter removed -- it did, until this was
# measured. testdata/skill_prose.diff is three files cut from ATOM#2762's own diff, and
# with the content filter off they add 18 rule ids (Triton, stream, dtype) to a diff
# whose only real code is one kernel line.
t "skill prose does not pollute a real-code diff" \
  "$(_rules_of "$_kern$(cat "$S/testdata/skill_prose.diff")")" \
  "$(_rules_of "$_kern")"

# Rejected validation evidence must degrade the review, not delete it. The regression this
# pins is one that actually happened on the first live auto-validation run: the consumer ran
# under errexit, so one missing optional import aborted fetch.sh and produced no card at all
# -- indistinguishable, to the human waiting on it, from the bot being down. _degrade_test.sh
# extracts the real consumer region out of fetch.sh by line markers (not a replica of it) and
# drives it with a report for the wrong head, which must be refused AND survived.
t "rejected validation evidence degrades instead of aborting" \
  "$(bash "$S/_degrade_test.sh" "$S" 2>&1 | tail -1)" "ok"

# A fetch that dies must say why, in the log, in terms the runner can act on. The live run
# this pins: a spent GitHub API quota ended the log mid-sentence after "fetch..." -- errexit
# aborted inside the pipeline before the classification could run, and the exit trap wrote a
# status file while printing nothing. "Check gh auth/token" would also have been the wrong
# advice: the token was fine and a quota was empty, which resets on a clock.
t "a dead fetch names the cause the runner can act on" \
  "$(bash "$S/_fetchfail_test.sh" "$S" 2>&1 | tail -1)" "ok"

# check_citations.py's main() is executed here. The 34 pytest cases covered check(); main()
# was called by nothing, so a NameError in it survived review and a green gate -- citations.txt
# carried a traceback, and the publish step read that as "nothing flagged" and anchored freely.
t "the citation checker runs end to end" \
  "$(bash "$S/_citations_test.sh" "$S" 2>&1 | tail -1)" "ok"

echo "[merged tree, text outside the diff, scope]"
# testdata/merged_tree_fixture.sh builds a small repo in which main and the PR each moved
# after their merge base, in the shapes of ATOM#4082 (a caller main added with the arity
# the PR drops), #3718 (a call the PR adds without the argument main made required) and
# #3353 -> #3921 (a test main added that builds the class with __new__), plus a comment,
# a registry entry and a docs row the PR's change makes false (ATOM#3721, #3907).
_fx=$(mktemp -d)
read -r _A _B _C1 _C _D < <(bash "$S/testdata/merged_tree_fixture.sh" "$_fx/repo" 2>/dev/null)
git -C "$_fx/repo" diff "$_A" "$_C" > "$_fx/pr.diff"
git -C "$_fx/repo" diff "$_A" "$_D" > "$_fx/d.diff"
git -C "$_fx/repo" diff "$_C1" "$_C" > "$_fx/sub.diff"
_mc=$(python3 "$S/triage.py" maincallers "$_fx/pr.diff" "$_fx/repo" "$_B" "$_C" "$_B")
t "a caller main added with the arity the PR drops is found (ATOM#4082's shape)" \
  "$(grep -c '^MAIN-CALLER: mesh/tests.rs:2 passes 3 argument(s); it takes 2' <<<"$_mc")" "1"
t "a call the PR adds without the argument main made required is found (ATOM#3718's shape)" \
  "$(grep -c '^MAIN-CALLER: tests/test_pad.py:5 does not pass required flush' <<<"$_mc")" "1"
t "a __new__ builder misses the field the PR's __init__ now sets (ATOM#3353's shape)" \
  "$(grep -c '^INIT-BYPASS: tests/test_proc.py:5 builds Proc with __new__, calls run, and never sets greedy_only' <<<"$_mc")" "1"
t "a reference main added to a def the PR removes is found" \
  "$(grep -c '^REMOVED-NAME: atom/late.py:1 still names old_helper_name' <<<"$_mc")" "1"
t "the caller the PR itself updated is not reported" "$(grep -c 'mesh/use.rs' <<<"$_mc")" "0"
t "another crate's fn of the same name is not a caller" "$(grep -c 'othercrate::' <<<"$_mc")" "0"
t "a Python caller main added with the parameter the PR drops is found" \
  "$(grep -c '^MAIN-CALLER: tests/test_scale.py:10 passes 2 positional argument(s); it takes 1' <<<"$_mc")" "1"
t "a call made under pytest.raises is not a caller" "$(grep -c 'tests/test_scale.py:15' <<<"$_mc")" "0"
t "a call through **dict.fromkeys(signature(f).parameters) is not judged by names" \
  "$(grep -c 'scale(\*\*args)' <<<"$_mc")" "0"
t "a builder that only runs a base __init__ on its object and reaches unrelated methods is not reported (ATOM#3810's false row)" \
  "$(grep -c '^INIT-BYPASS: tests/test_scale.py' <<<"$_mc")" "0"
t "a narrowed method named like a tensor method is not matched against every .reshape(" \
  "$(grep -c '^MAIN-CALLER:.*reshape' <<<"$_mc") $(grep -c '^not checked (a builtin or tensor method name.*reshape' <<<"$_mc")" "0 1"
t "the artifact names its blind spots" "$(grep -c '^not checked by construction:' <<<"$_mc")" "1"
t "a PR that only adds an optional parameter binds everywhere" \
  "$(python3 "$S/triage.py" maincallers "$_fx/d.diff" "$_fx/repo" "$_B" "$_D" "$_B" \
     | grep -c '^CALLERS BIND')" "1"
t "a Rust closure's |a, b| is one argument, and block comments and raw strings are blanked" \
  "$(python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); import _rust_calls as r
print(len(r.split_top("x, |a, b| a + b, move |c| c")),
      r.rs_code("f(/* a, b */ 1, r#\"x, \"y\"#)").count(","))' "$S")" "3 1"
_st=$(python3 "$S/triage.py" staletext "$_fx/pr.diff" "$_fx/repo" "$_B" "$_C")
t "the registry comment above the env entry is found, though it never names the variable" \
  "$(grep -c '^STALE-TEXT: atom/utils/envs.py:2 (not in this diff) names ATOM_HOLD_S' <<<"$_st")" "1"
t "the env var's docs row is found" \
  "$(grep -c '^STALE-TEXT: docs/environment_variables.md:3 ' <<<"$_st")" "1"
t "a comment naming a def the PR removes is found" \
  "$(grep -c '^STALE-TEXT: atom/notes.py:1 .*old_helper_name, which this PR removes' <<<"$_st")" "1"
t "every hit names the changed file:line, so the finding can anchor in the PR" \
  "$(grep '^STALE-TEXT:' <<<"$_st" | grep -vc '([^ ()]*:[0-9][0-9]*)')" "0"
t "text inside the PR's own hunks is not reported" "$(grep -c '^STALE-TEXT: atom/models/minimax_m3/gate.py' <<<"$_st")" "0"
t "a generic switch whose docs name no model is not reported for a new condition" \
  "$(grep -c 'ATOM_GEN_SWITCH' <<<"$_st")" "0"
t "a docs row naming a model only as an exception to every other model scopes nothing" \
  "$(grep -c 'ATOM_GEN2' <<<"$_st")" "0"
# S1's claims on a variable whose definition the PR edits: each line shows what is false.
t "a registry comment without the exception the docs row gains is a claim (ATOM#3907)" \
  "$(grep -c '^STALE-TEXT: atom/utils/envs.py:9 .*ATOM_WAIT_S, in the variable.s own description, which still states without exception' <<<"$_st")" "1"
t "a registry comment keeping a term the docs row replaced is a claim (ATOM#2037)" \
  "$(grep -c '^STALE-TEXT: atom/utils/envs.py:11 .*ATOM_FILL, and repeats a term' <<<"$_st")" "1"
t "a registry comment keeping a limit the docs row lifts is a claim (ATOM#3225)" \
  "$(grep -c '^STALE-TEXT: atom/utils/envs.py:13 .*ATOM_MIDSTEP, .*still states a limit' <<<"$_st")" "1"
t "a doc stating the default the PR flips is a claim" \
  "$(grep -c '^STALE-TEXT: docs/guide.md:1 .*ATOM_FLAG, and states the default this PR changes' <<<"$_st")" "1"
t "a flag the PR's removed line defines is a claim where a doc still names it" \
  "$(grep -c '^STALE-TEXT: docs/guide.md:4 .*--legacy-mode, which this PR removes' <<<"$_st")" "1"
# ... and the shapes that made 37 of main's 44 old fires false are not claims.
t "a mention a changed variable's text does not contradict is listed, not derived" \
  "$(grep -c '^MENTION: docs/guide.md:2 names ATOM_FILL' <<<"$_st") $(grep -c '^STALE-TEXT: docs/guide.md:2' <<<"$_st")" "1 0"
t "a registry comment whose docs row only grows is a mention" \
  "$(grep -c '^STALE-TEXT:.*ATOM_OTHER' <<<"$_st") $(grep -c '^MENTION: atom/utils/envs.py:15 names ATOM_OTHER' <<<"$_st")" "0 1"
t "a variable the PR introduces has no earlier meaning to go stale" \
  "$(grep -c 'ATOM_NEW' <<<"$_st")" "0"
t "a flag the PR removes only from prose (another tool's flag) is not reported" \
  "$(grep -c -- '--no-graph-mode' <<<"$_st")" "0"
t "mentions alone derive nothing" \
  "$(mkdir -p "$_fx/mwork"; { echo 'STATUS: complete'; grep '^MENTION:' <<<"$_st"; } > "$_fx/mwork/stale_text.txt"
     printf 'STATUS: complete\nCALLERS BIND: x\n' > "$_fx/mwork/main_callers.txt"
     python3 "$S/triage.py" rules "$_fx/pr.diff" "" "$_fx/mwork" | grep -c 'text-outside-diff')" "0"
t "a diff changing no env var and removing nothing reports no out-of-diff text" \
  "$(python3 "$S/triage.py" staletext "$_fx/d.diff" "$_fx/repo" "$_B" "$_D" | grep -c '^NO OUT-OF-DIFF TEXT')" "1"
# What the M3 held-out run found false, as unit cases: a docstring's "or" is prose, not a
# condition (ATOM#2610), and a model named as an example scopes nothing (ATOM#3091).
t "a docstring line is not a condition; an example names no scope; a model named in passing is covered" \
  "$(python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); import _stale_text as s, _env_claims as e
class R:
    def py_spans(self, path, rev=None):
        return s.py_text_spans("def f():\n    \"\"\"Pick A\n    or B when ATOM_X is set.\"\"\"\n")
print(bool(s.CONDITION.search(s.code_part(R(), "atom/x.py", 3, "    or B when ATOM_X is set.\"\"\"", None))),
      bool(s.re.search(e.MODEL_ALIASES["gpt_oss"], e.NOT_SCOPE.sub(" ", "swiglu models (gpt-oss) only"))),
      bool(s.re.search(e.MODEL_ALIASES["kimi"], e.NOT_SCOPE.sub(" ", "replays it, e.g. kimi-k3 at mtp_k=2."))),
      bool(s.re.search(e.MODEL_ALIASES["kimi"], e.NOT_SCOPE.sub(" ", "covers kimi-k3 (r=256)"))))
class D:
    def text(self, path, rev=None):
        return "| **ATOM_X** | 1 | Kimi-K3 only (~189 GiB for V4.1-Flash). |"
h = [("docs/environment_variables.md", 1, "")]
print(e.doc_omits_family(D(), "atom/models/deepseek_v41/x.py", h),
      e.doc_omits_family(D(), "atom/models/minimax_m3/x.py", h))' "$S" | tr '\n' ' ')" \
  "False False False True False True "
mkdir -p "$_fx/work"
printf '%s\n' "$_mc" > "$_fx/work/main_callers.txt"
printf '%s\n' "$_st" > "$_fx/work/stale_text.txt"
t "the two artifacts derive B5 and S1, and a diff adding a condition derives STEP6" \
  "$(python3 "$S/triage.py" rules "$_fx/pr.diff" "" "$_fx/work" \
     | grep -oE 'callers-on-main|text-outside-diff|review-method' | sort | tr '\n' ' ')" \
  "callers-on-main review-method text-outside-diff "
t "a diff adding no condition to non-test code does not derive STEP6" \
  "$(git -C "$_fx/repo" diff "$_A" "$_C1" > "$_fx/c1.diff"
     python3 "$S/triage.py" rules "$_fx/c1.diff" | grep -c 'review-method')" "0"
t "without the artifacts neither tree family derives" \
  "$(python3 "$S/triage.py" rules "$_fx/pr.diff" | grep -c 'callers-on-main\|text-outside-diff')" "0"
t "a clean artifact derives neither" \
  "$(printf 'STATUS: complete\nCALLERS BIND: x\n' > "$_fx/work/main_callers.txt"
     printf 'STATUS: complete\nNO OUT-OF-DIFF TEXT: x\n' > "$_fx/work/stale_text.txt"
     python3 "$S/triage.py" rules "$_fx/pr.diff" "" "$_fx/work" | grep -c 'callers-on-main\|text-outside-diff')" "0"
python3 "$S/triage.py" rules "$_fx/pr.diff" "" "$_fx/work" > "$_fx/rules.txt" 2>/dev/null
printf '    [callers-on-main     ] B5\n    [text-outside-diff   ] S1\n' >> "$_fx/rules.txt"
t "expand injects the STEP6 section and the S1 body" \
  "$(python3 "$S/triage.py" expand "$_fx/rules.txt" "$S/rules.md" 2>/dev/null \
     | grep -c '^### STEP6 — \|^\*\*S1 — ')" "2"
t "expand injects STEP4's section, which it used to drop silently" \
  "$(printf '    [tier1-every-request ] STEP4 A2 D4\n' > "$_fx/r4.txt"
     python3 "$S/triage.py" expand "$_fx/r4.txt" "$S/rules.md" 2>/dev/null | grep -c '^### STEP4 — ')" "1"
# One host-cost rule, stated in the maintainer's lens and quoted by STEP6: if either is
# edited alone, a reviewer reading both gets two instructions again.
_rule() { tr '\n' ' ' < "$1" | tr -s ' ' | grep -o 'a per-call host cost on a default path[^.]*\. Unmeasured, ask for one same-node A/B rather than assert a cost\.'; }
t "STEP6 quotes maintainer-lens §3.4's host-cost rule word for word" \
  "$([ -n "$(_rule "$S/rules.md")" ] && [ "$(_rule "$S/rules.md")" = "$(_rule "$S/references/maintainer-lens.md")" ] && echo same)" "same"

# Scope: what the card reviewed. fetch.sh writes provenance.txt; the card copies its first
# line; the `scope` gate passes only `Scope: full` at the head pr_meta.json recorded, and,
# given the repo, recomputes from git that pr.diff is the PR's diff from its merge base
# with the recorded baseRefOid.
printf '{"number": 7, "headRefOid": "%s", "baseRefOid": "%s"}' "$_C" "$_B" > "$_fx/meta.json"
_pv=$(python3 "$S/triage.py" provenance "$_fx/pr.diff" "$_fx/meta.json" "$_fx/repo")
_pl=$(head -1 <<<"$_pv")
t "the PR's merge-base..head diff is scope full, and the line reads as prose" \
  "$_pl" "Scope: full -- PR #7 at head ${_C:0:12}, merge base ${_A:0:12}: 10 files +27 -17"
t "a sub-range of the PR (a delta scan) is scope partial" \
  "$(python3 "$S/triage.py" provenance "$_fx/sub.diff" "$_fx/meta.json" "$_fx/repo" \
     | head -1 | sed 's/ --.*//')" "Scope: partial"
_scope_w() {  # <dir> <card scope line or -> [provenance text] -> builds a fetch.sh-shaped WORK
  mkdir -p "$1"; cp "$_fx/pr.diff" "$1/pr.diff"; cp "$_fx/meta.json" "$1/pr_meta.json"
  printf '%s\n' "${3:-$_pv}" > "$1/provenance.txt"
  { printf '## ATOM PR #7 — t\n\n**what**\n\nReview: ✅ LGTM\nCoverage: 1 files\n'
    [ "$2" = - ] || printf '%s\n' "$2"
    printf 'Validation (deterministic): N/A -- no runtime surface changed\n'; } > "$1/card.md"
}
_scope() {  # <dir> [repo] -> pass, or the first problem kind
  python3 "$S/triage.py" scope "$1/card.md" "$1" ${2:+"$2"} 2>/dev/null | head -1 | sed 's/^SCOPE: full.*/pass/; s/:.*//'
}
_scope_w "$_fx/s1" "$_pl"
t "a card carrying the full-scope line at the fetched head passes the scope gate" "$(_scope "$_fx/s1")" "pass"
t "... and passes it when the gate recomputes the diff from git" "$(_scope "$_fx/s1" "$_fx/repo")" "pass"
_scope_w "$_fx/s2" -
t "a card without the Scope line fails it" "$(_scope "$_fx/s2")" "MISSING-SCOPE"
_scope_w "$_fx/s3" "${_pl% *} -0"
t "a card whose Scope line was edited fails it" "$(_scope "$_fx/s3")" "ALTERED-SCOPE"
_scope_w "$_fx/s4" "$_pl"; printf '{"number": 7, "headRefOid": "%s", "baseRefOid": "%s"}' "$_B" "$_B" > "$_fx/s4/pr_meta.json"
t "a card for a head other than the one fetched fails it" "$(_scope "$_fx/s4")" "HEAD-MISMATCH"
_scope_w "$_fx/s5" "$_pl"; cp "$_fx/sub.diff" "$_fx/s5/pr.diff"
t "a pr.diff swapped for a sub-range after the fetch fails it" "$(_scope "$_fx/s5")" "DIFF-CHANGED"
_ppv=$(python3 "$S/triage.py" provenance "$_fx/sub.diff" "$_fx/meta.json" "$_fx/repo")
_scope_w "$_fx/s6" "$(head -1 <<<"$_ppv")" "$_ppv"; cp "$_fx/sub.diff" "$_fx/s6/pr.diff"
t "a partial-scope card fails it even when copied verbatim" "$(_scope "$_fx/s6")" "PARTIAL-SCOPE"
# The word `full` is not trusted: a sub-range whose provenance and card were both edited
# to say `full` passes every check a file can make, and fails once git recomputes it.
_fpv=$(sed '1s/^Scope: partial/Scope: full/' <<<"$_ppv")
_scope_w "$_fx/s8" "$(head -1 <<<"$_fpv")" "$_fpv"; cp "$_fx/sub.diff" "$_fx/s8/pr.diff"
t "a sub-range relabelled full passes the file checks but not the recomputation" \
  "$(_scope "$_fx/s8") $(_scope "$_fx/s8" "$_fx/repo")" "pass PARTIAL-SCOPE"
_scope_w "$_fx/s7" "$_pl"; rm -f "$_fx/s7/provenance.txt"
t "a WORK with no provenance.txt (a card from before this gate) fails it" "$(_scope "$_fx/s7")" "NO-PROVENANCE"
t "the card gate refuses a fetch.sh card with no Scope line" \
  "$(python3 "$S/triage.py" card "$_fx/s2/card.md" /dev/null /dev/null /dev/null "$_fx/s2/pr.diff" \
     2>/dev/null | grep -c '^MISSING-SCOPE')" "1"
# run_gates finds triage.py under the project root it is given, so the fixture repo gets
# this skill linked in (untracked: the trees the gate reads are unchanged).
mkdir -p "$_fx/repo/.claude/skills"; ln -s "$S" "$_fx/repo/.claude/skills/review-pr"
t "run_gates runs the scope gate last, with the repo, and it decides pass and fail" \
  "$(python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); import _lib
for w in sys.argv[3:]:
    r = _lib.run_gates(w, sys.argv[2])
    print(r[-1][0], r[-1][1])' "$S" "$_fx/repo" "$_fx/s1" "$_fx/s8" | tr '\n' ' ')" \
  "scope 0 scope 1 "
# fetch.sh's own region, extracted by its markers and run on the fixture: the artifacts are
# written BEFORE `rules` derives, so the tree families can fire at all.
_fw="$_fx/fetchwork"; mkdir -p "$_fw"
cp "$_fx/pr.diff" "$_fw/pr.diff"
printf '{"number": 7, "headRefOid": "%s", "baseRefOid": "%s", "title": "t"}' "$_C" "$_B" > "$_fw/pr_meta.json"
_from=$(grep -n "^# Step 1's three forensics" "$S/fetch.sh" | cut -d: -f1)
_to=$(grep -n 'auto_validation_outcome.txt${HAVE_EVIDENCE:+ evidence.txt}"$' "$S/fetch.sh" | cut -d: -f1)
{ echo 'set -euo pipefail'
  printf 'WORK=%q; PROJECT_ROOT=%q; SKILLS_ROOT=%q; BASE_SHA=%q; HEAD_SHA=%q; PR_BASE=%q; HEAD_FILES=\n' \
    "$_fw" "$_fx/repo" "$(dirname "$S")" "$_B" "$_C" "$_B"
  sed -n "${_from},${_to}p" "$S/fetch.sh"; } > "$_fx/region.sh"
_fo=$(bash "$_fx/region.sh" 2>&1)
t "fetch.sh writes provenance, callers and stale text, then derives from them" \
  "$(head -c 12 "$_fw/provenance.txt"; grep -c '^MAIN-CALLER' "$_fw/main_callers.txt"
     grep -oE 'callers-on-main|text-outside-diff' "$_fw/rules.txt" | sort | tr '\n' ' ')" \
  "Scope: full 3
callers-on-main text-outside-diff "
t "fetch.sh lists the three new artifacts it wrote" \
  "$(grep '^artifacts:' <<<"$_fo" | grep -o 'provenance.txt main_callers.txt stale_text.txt')" \
  "provenance.txt main_callers.txt stale_text.txt"
rm -rf "$_fx"
t "a forensic step that cannot run says not-run or partial, and never ends the review" \
  "$(bash "$S/_forensics_degrade_test.sh" "$S" 2>&1 | tail -1)" "ok"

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
# raising the per-agent timeout alone leaves the refuter unable to start: the worker runs for
# an hour, the independent gate reds, the review is withheld, and the failure is reported as a
# timeout whose named fix makes it worse. Hit for real while re-reviewing ATOM#2762.
_budget_pair() {  # <agent> <budget> -> rc of run_one's precondition
  ( ATOM_AGENT_TIMEOUT=$1 ATOM_RUN_BUDGET=$2 \
    timeout 20 bash "$S/run_one.sh" 0 x/y >/dev/null 2>&1; echo $? )
}
# The old gate here forbade any other workflow from using the review runner's label, to
# prop up a box_busy() that counted only its own runs. That ban cost every review in a repo
# the day one landed (aiter#8255). What has to hold instead is that watchdog watches the
# label the job actually runs on -- checked on its own, because a watchdog whose behaviour
# tests also fail would hide whether this gate still bites.
_label_gate() {  # <RUNNER_LABEL to plant> -> does check_prompts refuse?
  r=$(mktemp -d); d="$r/.claude/skills/review-pr"
  mkdir -p "$d" "$r/.github/workflows"; cp -r "$S"/. "$d/" 2>/dev/null
  cp "$S/../../../.github/workflows/"*.y*ml "$r/.github/workflows/" 2>/dev/null
  python3 -c '
import pathlib, re, sys
p = pathlib.Path(sys.argv[1], "watchdog.py")
p.write_text(re.sub(r"^RUNNER_LABEL = .[^\"]+.$", "RUNNER_LABEL = \"%s\"" % sys.argv[2],
                    p.read_text(), count=1, flags=re.M))' "$d" "$1"
  out=$(python3 "$d/check_prompts.py" 2>&1 | grep -c "is not the review job.s label")
  rm -rf "$r"
  printf '%s\n' "$out"
}
t "a watchdog watching the wrong label is refused" "$(_label_gate wrong-box)" "1"
t "and the right one is not" "$(_label_gate atom-bot)" "0"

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
# anchoring rule (span anchors and the permalinks for what cannot be anchored included), and
# the degrade-to-summary fallback. Run them from here so they are not a
# file nobody executes -- a test suite that only runs when someone remembers it is the same
# kind of silence this script exists to break. pytest is not part of the runner's baseline,
# so its absence is reported out loud rather than passed over: a check that did not run is
# not a check that passed, and it is counted red in neither direction here, it is SAID.
if python3 -c "import pytest" 2>/dev/null; then
  pt=$(cd "$S" && python3 -m pytest _publish_test.py -q 2>&1); pt_rc=$?
  n=$(printf '%s\n' "$pt" | grep -oE '[0-9]+ passed' | grep -oE '^[0-9]+' || echo 0)
  if [ "$pt_rc" -eq 0 ]; then
    echo "  ✅ _publish_test.py: ${n:-0} passed (--post closure, anchoring + spans + permalinks, degrade-to-summary)"
    ok=$((ok + 1))
  else
    printf '%s\n' "$pt" | grep -E '^(FAILED|ERROR)' | sed 's/^/  ❌ /' || true
    echo "  ❌ _publish_test.py failed — run: python3 -m pytest $S/_publish_test.py"
    bad=$((bad + 1))
  fi
else
  echo "  ⏭️  _publish_test.py NOT RUN — no pytest on this box. The --post closure, the"
  echo "      anchoring rule (spans, permalinks) and the degrade-to-summary fallback are"
  echo "      unverified here."
fi

echo "[notify decision]"
# _notify_test.py drives main() over a fake transport: the decision that guarded the first
# live run's silent failure -- set notified=true only when a comment actually landed. The two
# no-network paths are driven above as subprocesses of _notify.py; the posting paths live in
# these pytest cases. Same rule as the publish block: run from here so the suite cannot sit
# as a file nobody executes, and a missing pytest is said out loud, not skipped into silence.
if python3 -c "import pytest" 2>/dev/null; then
  pt=$(cd "$S" && python3 -m pytest _notify_test.py -q 2>&1); pt_rc=$?
  n=$(printf '%s\n' "$pt" | grep -oE '[0-9]+ passed' | grep -oE '^[0-9]+' || echo 0)
  if [ "$pt_rc" -eq 0 ]; then
    echo "  ✅ _notify_test.py: ${n:-0} passed (created/redirected/empty-2xx/raising transports -> notified only on landing)"
    ok=$((ok + 1))
  else
    printf '%s\n' "$pt" | grep -E '^(FAILED|ERROR)' | sed 's/^/  ❌ /' || true
    echo "  ❌ _notify_test.py failed — run: python3 -m pytest $S/_notify_test.py"
    bad=$((bad + 1))
  fi
else
  echo "  ⏭️  _notify_test.py NOT RUN — no pytest on this box. The notified-only-on-landing"
  echo "      decision is unverified here."
fi

echo "=== $ok green / $bad red ==="
[ "$bad" -eq 0 ]
