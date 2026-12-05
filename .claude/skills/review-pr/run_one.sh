#!/usr/bin/env bash
# Headless review of one PR: fetch -> finders -> verifiers -> gates -> collect.
# Lives in the review-pr skill dir and drives the rest of the skill (calls its fetch.sh and
# triage.py). Pure GLM on the box (claude-glm), no claude-mix. Publishing is a separate step
# (_publish.py); this script does not publish.
#
# This is the backend of the atom-bot review workflow, and can also be run by hand.
#
# ⚠️ Must run in a plain terminal / the runner, NOT inside an auto-mode Claude session — the
#    auto-mode classifier blocks a headless sub-agent launched with
#    --dangerously-skip-permissions as "Create Unsafe Agents". A runner is a plain shell.
#
# ⚠️ Cross-family strength: one verifier seat (the default) is the refuter alone --
#    ATOM_REVIEW_REFUTER_AGENT, else the worker's own GLM. With more seats they alternate
#    between a second family and the worker's, so a panel is mixed whenever one exists.
set -euo pipefail

# Cheapest precondition first, and the only one that needs no environment: this runs
# BEFORE the repo is located, so a misconfigured pair is refused in a directory where
# run_one could not start at all. Below, `git rev-parse` would fail first and report
# 128, which says nothing about the knobs.
: "${ATOM_RUN_BUDGET:=7200}"      # 120 min, under the job's timeout-minutes of 150
: "${ATOM_AGENT_TIMEOUT:=2400}"   # 40 min per agent attempt; one default, read everywhere below
# The two knobs are coupled, and the coupling has no other enforcement. A review runs TWO
# phases in series -- the finders, then the verifiers, each phase's agents at once -- and
# the budget gate below refuses to START a phase that cannot finish inside the deadline. So
# if a raised ATOM_AGENT_TIMEOUT leaves less than one more phase's worth of budget, the
# verifiers never run, every finding is held back, and the review says nothing. Raising one knob alone is
# the obvious thing to do and it silently breaks the run an hour later, reported as a
# timeout whose named fix (raise AGENT_TIMEOUT) makes it worse. Caught here instead, where
# the numbers are, before any work is spent.
if [ $(( ATOM_AGENT_TIMEOUT * 2 )) -gt "$ATOM_RUN_BUDGET" ]; then
  echo "::error title=review-pr::ATOM_AGENT_TIMEOUT=${ATOM_AGENT_TIMEOUT}s x2 phases (finders + verifiers) exceeds ATOM_RUN_BUDGET=${ATOM_RUN_BUDGET}s, so the verifiers could not start and the review would be withheld after the finders had already run. Raise ATOM_RUN_BUDGET to at least $(( ATOM_AGENT_TIMEOUT * 2 ))s, or lower ATOM_AGENT_TIMEOUT." >&2
  exit 2
fi

PR="${1:?usage: run_one.sh <pr> [owner/repo]}"
REPO="${2:-ROCm/ATOM}"
SKILL="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # .claude/skills/review-pr
PROJ="$(git -C "$SKILL" rev-parse --show-toplevel)"     # repo root
STATUS="${GITHUB_WORKSPACE:-$PROJ}/.atom-review-status"
rm -f "$STATUS"   # fresh run: never inherit a previous run's verdict
# GUARANTEE a responsible person is always identified: any non-zero exit OR a signal kill (the
# agent/job timeout kills with SIGTERM, which skips a plain EXIT trap) that did NOT classify
# itself still leaves a status so _notify.py routes it -- to the bot owner (flow) for triage --
# instead of dying silently. Trap both the exit and the terminating signals.
# "see the job log" is the one thing this must not say silently: the log is where the reader
# already is. An unclassified exit used to write STATUS and print nothing, so a run that died
# inside the fetch pipeline ended the log mid-sentence after "fetch..." with no line saying so.
_on_exit() { local ec=$?; if [ "$ec" -ne 0 ] && [ ! -f "$STATUS" ]; then printf "flow\trun_one exited unexpectedly (code %s) with no classified failure -- see the job log\n" "$ec" > "$STATUS"; echo "run_one exited unexpectedly (code $ec) with no classified failure -- the last line above is where it stopped" >&2; fi; _drop_worktrees; return 0; }
# The agents' runners go too: each sandbox dies with its parent (--die-with-parent).
_on_signal() { kill $(jobs -p) 2>/dev/null || true; [ -f "$STATUS" ] || { printf "flow\trun_one was killed by a signal (likely the job or agent timeout) -- see the job log\n" > "$STATUS"; echo "run_one was killed by a signal (likely the job or agent timeout)" >&2; }; _drop_worktrees; exit 143; }
# Keeping WORK on failure is deliberate (see the success-path cleanup at the end) --
# a human paged about a failure needs steps.json and card.md to see what the run
# actually produced. But the two git worktrees under it are ~99.5% of its size AND
# leave registrations in $PROJ that nothing prunes on a failure path: on a long-lived
# self-hosted runner shared with aiter's bot, that grows without bound. Drop the
# checkouts (reproducible), keep the ~200K of text artifacts (not reproducible).
_drop_worktrees() {
  [ -n "${W:-}" ] || return 0
  for wt in "$W/merge-target" "$W/head"; do
    [ -d "$wt" ] && git -C "$PROJ" worktree remove --force "$wt" 2>/dev/null || true
  done
  git -C "$PROJ" worktree prune 2>/dev/null || true
}
trap _on_exit EXIT
trap _on_signal TERM INT

# The workflow's timeout-minutes is the real ceiling: AGENT_TIMEOUT x RETRIES x (worker+refuter)
# can exceed it, and a run killed at the job cap dies mid-agent with no classified status. Cap the
# retries against a deadline that sits inside it instead. Anchored here, at the start: the fetch,
# the prompt check and the health probe all spend the same wall clock the agents do, and a budget
# that starts counting after them can still overrun the job cap.
# Both defaults are set at the top of this file, before the budget precondition that
# needs them. Declaring them twice would mean changing one and silently keeping the other.
# Wider than aiter's 100/120: validate-atom-pr (P2) stands up two model-serving instances inside
# the same run, and that extra wall clock has to fit inside the budget alongside the review itself.
DEADLINE=$(( $(date +%s) + ATOM_RUN_BUDGET ))

# GLM-5.3 is not in Claude's model catalog; disable the unknown-model window enforcement.
# The container runs as root; declare the docker sandbox so headless tools work.
export CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT=1 CLAUDE_GLM_QUIET=1 IS_SANDBOX=1 PYTHONUTF8=1
# Kernel validation off unless a GPU of the matching arch is present; report the gap honestly.
export REVIEW_AUTO_VALIDATE="${REVIEW_AUTO_VALIDATE:-0}"

# gh's own login may be broken (GraphQL 401 observed) while ~/.git-credentials is fine. If so,
# hold the token in a PLAIN var and hand it only to fetch.sh's env below -- never `export` it, or
# the headless review agent (--dangerously-skip-permissions on untrusted PR content) inherits a
# GitHub token from its environment. RUNNER-SETUP.md's GH_CONFIG_DIR path avoids needing this.
GH_FALLBACK_TOK=""
if ! gh api repos/"$REPO" --jq .full_name >/dev/null 2>&1; then
  GH_FALLBACK_TOK=$(sed -n 's#https://\([^:]*\):\([^@]*\)@github.com#\2#p' ~/.git-credentials | head -1)
fi

# The box's Claude entrypoint. Default is claude-glm (resolves a remote GLM over a tunnel);
# on a box that hosts GLM itself, set ATOM_REVIEW_AGENT to a local `claude` pointed at the
# on-box endpoint (ANTHROPIC_BASE_URL=http://localhost:<port>), so no tunnel/wrapper is needed.
AGENT="${ATOM_REVIEW_AGENT:-claude-glm}"
WORKER_CMD=("$AGENT" -p --dangerously-skip-permissions)
# Cross-family (restores the verifiers' value): point ATOM_REVIEW_REFUTER_AGENT at an
# entrypoint of a DIFFERENT model family. It must be a single executable: the panel
# appends `-p --dangerously-skip-permissions` after it, so a value carrying its own flags
# (`claude-glm --backend kimi`) is not runnable here. `refuter-kimi` in this directory is
# that wrapper for the Kimi backend; an Opus entrypoint works directly.
# One verifier seat (ATOM_REVIEW_VERIFIERS=1, the default) is REFUTER_BIN, which stays
# same-family unless ATOM_REVIEW_REFUTER_AGENT is set -- decided 2026-11-09 on the
# evidence then: cross-family ran end to end (refuter-kimi vs claude-glm, ATOM#3034) and
# killed 0 of 6, and the same-family refuter killed 6 of 254 over 64 runs, so one run
# could not separate them. With more seats the panel alternates a second family (that
# variable, else refuter-kimi when the worker is claude-glm, whose Kimi backend it calls)
# with the worker's own. agents.txt records which entrypoint sat in each seat, decided
# here in the shell so no agent reports on itself.
REFUTER_BIN="${ATOM_REVIEW_REFUTER_AGENT:-$AGENT}"
say() { echo "[run_one #$PR] $*"; }
# Classify a failed review and expose it so the notify step @-mentions the RIGHT owner:
#   atom -> GLM/backend | flow -> this review pipeline | env -> runner box.
# Who that resolves to is _notify.py's OWNERS table's job, not this comment's -- it drifted once
# naming a person by hand; see _notify.py's OWNERS for the live class -> owner map.
# Writes <class>TAB<message> to the status file the workflow reads, plus an ::error annotation.
fail() {  # <class> <exit-code> <message...>
  local cls="$1" code="$2"; shift 2
  say "$*"
  echo "::error title=${ATOM_BOT_LOGIN:-aiter-bot}::[$cls] $*"
  printf '%s\t%s\n' "$cls" "$*" > "$STATUS"
  exit "$code"
}

# Fail fast if check_prompts.py refuses. Drift is two of its checks; the rest guard the
# wiring around the review -- the fail classes, the run budget, OWNERS, the runner label,
# _publish.py's permission closure, where it anchors. Reporting
# every one of them as "prompts drifted" -- with the output that named the real one sent
# to /dev/null -- sends the owner to regenerate files that were never the problem. It
# happened: aiter#8255's review aborted on 2026-11-19 with that message against a tree
# whose prompts were verbatim-identical to SKILL.md.
# >>> prompt-gate (selftest extracts and runs this block verbatim)
_cp_out="$(python3 "$SKILL/check_prompts.py" 2>&1)" || {
  printf '%s\n' "$_cp_out" >&2
  # Both greps `|| true`: this script runs under `set -euo pipefail`, where a grep that
  # matches nothing fails the whole pipeline and takes the assignment -- and the script --
  # with it. That is the case these lines exist for, so without it the fallback below is
  # unreachable and the run dies with no classified status at all, which is the failure
  # this block was written to end.
  _why="$(printf '%s' "$_cp_out" | grep -m3 '^❌' | tr '\n' ';' | sed 's/;$//' || true)"
  # A crash before any check prints a traceback and no ❌. If a later crash follows a
  # reported check failure, keep that ❌ as the reason; otherwise use the last output line.
  [ -n "$_why" ] || _why="$(printf '%s' "$_cp_out" | grep -v '^$' | tail -1 || true)"
  fail flow 4 "check_prompts.py refused: ${_why:-no output; run it by hand}"
}
# <<< prompt-gate

# GLM health-gate: a review is worthless if the backend is down, and a dead GLM otherwise
# hangs ~40s per agent call and dies silently mid-review. When a direct endpoint is configured
# (ANTHROPIC_BASE_URL, i.e. an on-box GLM), deep-probe it with a REAL 1-token inference — not
# the shallow /health, which stays green while inference is wedged — and fail fast with a clear
# signal. claude-glm mode resolves its own endpoint, so there is nothing to probe here.
if [ -n "${ANTHROPIC_BASE_URL:-}" ]; then
  say "GLM health probe..."
  _probe_t0=$(date +%s)
  # ANTHROPIC_BASE_URL names where to reach the backend, not what shape it speaks: an on-box
  # GLM is usually OpenAI-compatible (/v1/chat/completions, tried first, below), but some boxes
  # put an Anthropic-style endpoint behind this same var (serves /v1/messages, its own headers)
  # -- e.g. a corporate gateway inherited into the environment. Forward any gateway-specific
  # headers the operator configured (ANTHROPIC_CUSTOM_HEADERS, "Name: value, Name2: value2" --
  # same format Claude Code itself reads) to both probe shapes.
  _hdrs=(-H 'Content-Type: application/json')
  if [ -n "${ANTHROPIC_CUSTOM_HEADERS:-}" ]; then
    while IFS= read -r _h; do
      [ -n "$_h" ] && _hdrs+=(-H "$_h")
    done < <(printf '%s' "$ANTHROPIC_CUSTOM_HEADERS" | tr ',' '\n' | sed 's/^ *//')
  fi
  _code=$(curl -s -m "${ATOM_GLM_PROBE_TIMEOUT:-30}" --noproxy '*' \
    "$ANTHROPIC_BASE_URL/v1/chat/completions" "${_hdrs[@]}" \
    -d "{\"model\":\"${ANTHROPIC_MODEL:-/models/GLM-5.3}\",\"messages\":[{\"role\":\"user\",\"content\":\"ping\"}],\"max_tokens\":1}" \
    -o /dev/null -w '%{http_code}' 2>/dev/null || true)
  _code2=""
  if [ "$_code" != "200" ]; then
    _code2=$(curl -s -m "${ATOM_GLM_PROBE_TIMEOUT:-30}" --noproxy '*' \
      "$ANTHROPIC_BASE_URL/v1/messages" "${_hdrs[@]}" \
      -H "x-api-key: ${ANTHROPIC_API_KEY:-}" -H 'anthropic-version: 2023-06-01' \
      -d "{\"model\":\"${ANTHROPIC_MODEL:-claude-sonnet-5}\",\"max_tokens\":1,\"messages\":[{\"role\":\"user\",\"content\":\"ping\"}]}" \
      -o /dev/null -w '%{http_code}' 2>/dev/null || true)
    [ "$_code2" = "200" ] && _code="$_code2"
  fi
  if [ "$_code" != "200" ]; then
    # A 404 on BOTH shapes means the endpoint answered HTTP and simply doesn't recognize
    # either path we tried -- a probe-shape/gateway-routing problem, not proof the backend is
    # dead. A connection failure/timeout (curl reports "000" or empty) or a 5xx on either
    # attempt is the real "wedged or down" signal this probe exists to catch, so that still
    # aborts hard below -- only the specific both-404 case is ambiguous enough to not be worth
    # paging the model owner over. If this were escalated at all it would be class `env` (a
    # box/gateway configuration fact), never `glm` (the model owner didn't break this) -- but
    # it doesn't warrant failing the run either, so this path warns and continues instead.
    if [ "$_code" = "404" ] && [ "$_code2" = "404" ]; then
      say "WARN: GLM health probe got 404 on both OpenAI- and Anthropic-shape endpoints at $ANTHROPIC_BASE_URL -- treating as a probe/shape mismatch, not a dead backend. Proceeding (a genuinely dead backend will still surface as an agent timeout/failure below)."
    else
      fail glm 5 "GLM backend unavailable at $ANTHROPIC_BASE_URL (deep inference probe returned '$_code'${_code2:+ / '$_code2'})"
    fi
  else
    say "GLM ok"
    # Backend-slow fallback: one token this slow means several concurrent finders would not
    # finish inside the budget, so this run uses one finder, and the card says so.
    _probe_s=$(( $(date +%s) - _probe_t0 ))
    if [ "$_probe_s" -gt "${ATOM_SLOW_PROBE_S:-15}" ] && [ "${ATOM_REVIEW_FINDERS:-1}" != 1 ]; then
      say "GLM took ${_probe_s}s for one token -- one finder this run"
      ATOM_REVIEW_FINDERS=1
      ATOM_REVIEW_FINDERS_WHY="backend slow: one token took ${_probe_s}s"
    fi
  fi
fi

# 1) fetch (the skill's own Step-1 fetcher) -> WORK dir
say "fetch..."
FL="$(mktemp)"
# errexit must not win here. A failing fetch used to abort run_one inside this pipeline,
# before the classification below could run -- so the log ended mid-sentence after "fetch..."
# and the reader was left to guess. Take the status as a value and classify it.
set +e
if [ -n "$GH_FALLBACK_TOK" ]; then
  (cd "$PROJ" && GH_TOKEN="$GH_FALLBACK_TOK" GITHUB_TOKEN="$GH_FALLBACK_TOK" bash "$SKILL/fetch.sh" "$PR" "$REPO") 2>&1 | tee "$FL"
else
  (cd "$PROJ" && bash "$SKILL/fetch.sh" "$PR" "$REPO") 2>&1 | tee "$FL"
fi
set -e
# `|| true` is load-bearing under `set -euo pipefail`: on a dead fetch this grep matches
# nothing, exits 1, and pipefail makes the whole substitution fail -- a fatal assignment that
# killed run_one here, BEFORE any of the classification below could run.
W="$(grep -oE 'WORK=[^[:space:]]+/review-pr-[A-Za-z0-9]+' "$FL" | tail -1 | cut -d= -f2 || true)"
if [ -z "$W" ] || [ ! -d "$W" ]; then
  # Name the cause the runner can act on. "check gh auth/token, network, git and disk" sends
  # someone hunting a broken credential when the credential is fine and a quota is empty --
  # that one resets on a clock and the only correct response is to wait and re-run.
  if grep -qi 'rate limit' "$FL" 2>/dev/null; then
    rm -f "$FL"
    # "an hour at most" is not an answer anyone can plan around. GitHub's /rate_limit endpoint
    # does not itself count against the quota, so the exact refill time is readable even while
    # the quota is spent -- say the minute, and fall back to the vague form only if it cannot
    # be read. One line: what is wrong, how long, and that nothing was looked at.
    _rl=$(GH_TOKEN="$GH_FALLBACK_TOK" GITHUB_TOKEN="$GH_FALLBACK_TOK" \
      gh api rate_limit --jq '"\(.resources.core.limit) \(.resources.graphql.limit) \([.resources[].reset]|min)"' 2>/dev/null || true)
    _cl=${_rl%% *}; _gl=$(printf '%s' "$_rl" | cut -d" " -f2); _rs=$(printf '%s' "$_rl" | cut -d" " -f3)
    _rs=$(printf '%s' "$_rs" | grep -oE '^[0-9]+$' || true)
    # An authenticated account gets 5000/5000. 60 core with 0 graphql is the profile GitHub
    # leaves on an account it has restricted, and waiting does not change it -- telling someone
    # to come back in 40 minutes would send them to wait for something that never arrives.
    if [ "$_cl" = "60" ] && [ "$_gl" = "0" ]; then
      fail env 1 "GitHub is not throttling this bot, it has restricted the account: an authenticated token gets 5000 API calls an hour and this one is capped at 60 with GraphQL disabled entirely. Waiting will not clear it -- the account needs to be unflagged with GitHub, or the bot needs a different one. Nothing about this PR was examined."
    fi
    if [ -n "$_rs" ]; then
      _mins=$(( (_rs - $(date +%s) + 59) / 60 )); [ "$_mins" -lt 1 ] && _mins=1
      fail env 1 "GitHub's API quota for this bot is spent (the token is fine) -- it refills at $(date -u -d "@$_rs" '+%H:%M UTC'), in about ${_mins} min; re-comment then. Nothing about this PR was examined."
    fi
    fail env 1 "GitHub's API quota for this bot is spent (the token is fine) -- it refills on GitHub's own clock, within the hour; re-comment then. Nothing about this PR was examined."
  fi
  rm -f "$FL"
  fail env 1 "fetch produced no WORK dir -- check gh auth/token, network, git and disk on the runner"
fi
rm -f "$FL"

# applies.txt fix: the skill's fetch.sh checks `git apply` against PROJECT_ROOT's worktree but
# reports it as the merge target; re-check on the merge-target worktree checked out at BASE_SHA.
if [ -d "$W/merge-target" ]; then
  BASE=$(grep -oE '[0-9a-f]{40}' "$W/merge_target.txt" 2>/dev/null | head -1)
  if git -C "$W/merge-target" -c core.fileMode=false apply --check "$W/pr.diff" 2>"$W/.err2"; then
    echo "APPLIES: the diff still applies to merge target $BASE (rechecked on the merge-target worktree)" > "$W/applies.txt"
  elif grep -q 'double-application' "$W/applies.txt" 2>/dev/null; then
    # fetch.sh already diagnosed this as double-application: the PR is already merged and
    # BASE_SHA is downstream of the PR's own merge commit, so re-applying the diff conflicts
    # by construction -- not drift. That is a fact about commit ancestry (merge commit vs.
    # BASE_SHA), not about which working tree `git apply --check` ran against, so it still
    # holds when the recheck (on the correct merge-target tree) also comes back STALE. This
    # recheck exists to correct WHICH TREE was tested, not to discard a correct, more
    # specific diagnosis for the generic "needs a rebase" one.
    say "applies.txt: recheck on merge-target agrees (STALE) -- keeping fetch.sh's double-application diagnosis"
  else
    { echo "STALE: no longer applies to merge target $BASE -- the PR needs a rebase,"
      echo "  and any CI result on it describes a tree that has moved"
      sed 's/^/  /' "$W/.err2"; } > "$W/applies.txt"
  fi
fi
say "WORK=$W"
# Where the agents run. A replay (ATOM_REVIEW_HEAD) gets its own repository from fetch.sh,
# $W/repo: only the objects of the replayed head, the base tip of that time and the heads
# its kept reviews read, no remote, no FETCH_HEAD, this skill and REVIEW.md copied in. The agents run there
# and are told it is the project root, so nothing in the checkout this runs from -- later
# branches, today's main, the skill's eval cases -- is in their repository.
AGENT_ROOT="$PROJ"
if [ -d "$W/repo/.git" ]; then AGENT_ROOT="$W/repo"; fi

# The GLM backend can be slow or time out on a shared box. Give each agent ATOM_AGENT_TIMEOUT
# (default 2400s / 40min), enforced inside its sandbox (_sandbox.sh). A *timeout* is never
# retried -- a slow generation is slow on retry too; only a transient failure (dropped
# connection / 5xx) is retried, up to ATOM_REVIEW_RETRIES (default 2) attempts, requiring a
# non-empty output file to count the attempt as success.
run_agent() {  # <label> <prompt-file> <out-file> <state prefix> <cmd...>
  # The agents of a phase run in background subshells, where a variable set here is lost:
  # why a timeout happened goes to <state prefix>.cause for the caller to read, and attempt
  # n's sandbox describes itself in <state prefix>.<n>.info (fd 3, bwrap --info-fd).
  local label="$1" pf="$2" out="$3" st="$4"; shift 4
  local n=0 max="${ATOM_REVIEW_RETRIES:-2}" rc
  while :; do
    # Never start an attempt that cannot finish inside the run budget. The job cap would kill it
    # mid-flight, and a run killed there dies with no classified status at all -- worse than the
    # timeout it would have reported. Out of budget is a timeout, so say 124 and let the caller
    # treat it like one.
    if [ $(( $(date +%s) + ${ATOM_AGENT_TIMEOUT} )) -gt "$DEADLINE" ]; then
      # Out of budget is reported as a timeout so the caller does not retry it, but the two have
      # opposite fixes -- record which one happened so the page names the knob that helps.
      printf 'budget\n' > "$st.cause"
      say "$label: not enough run budget left to start an attempt"; return 124
    fi
    n=$((n + 1)); rm -f "$out"
    (cd "$AGENT_ROOT" && "$@" "$(cat "$pf")" 3>"$st.$n.info"); rc=$?
    [ "$rc" -eq 0 ] && [ -s "$out" ] && return 0
    if [ "$rc" -eq 124 ]; then
      printf 'agent\n' > "$st.cause"
      say "$label hit the ${ATOM_AGENT_TIMEOUT}s timeout -- not retrying a timeout"; return 124
    fi
    if [ "$n" -ge "$max" ]; then say "$label failed after $max attempts (GLM error?)"; return 1; fi
    say "$label attempt $n failed (rc=$rc, transient?); retrying in $((n * 10))s"; sleep $((n * 10))
  done
}

# Triage an agent failure. A timeout is this pipeline's own budget, not a backend fault, so it
# routes to flow -- a review that needs longer must never page the model owner.
agent_fail() {  # <label> <rc> <exit-code-for-a-backend-fault>
  if [ "$2" -eq 124 ]; then
    if [ "${AGENT_TIMEOUT_CAUSE:-}" = budget ]; then
      fail flow 6 "the $1 never started: ATOM_RUN_BUDGET=${ATOM_RUN_BUDGET}s for the whole run was already spent. Raising ATOM_AGENT_TIMEOUT makes this refusal fire sooner, not later -- raise the budget and the job's timeout-minutes together"
    fi
    fail flow 6 "the $1 did not finish within ATOM_AGENT_TIMEOUT=${ATOM_AGENT_TIMEOUT}s, so the review is withheld (nothing unverified is posted); the backend answered normally -- raise it in the runner .env and re-comment to retry"
  fi
  fail glm "$3" "the GLM $1 failed -- the backend errored or returned nothing"
}

# 2) the panel (SKILL.md Step 7.7; Anthropic's "How the Claude Code team does code review":
# finders in parallel, then verifiers voting). Each finder follows all of SKILL.md, with a
# primary lens when there are several, in its own directory, and writes card.json,
# steps.json and findings.jsonl; `_panel.py union` drops a finder whose files fail its
# checks and keeps the rest. Each verifier gets its own seat (_panel.py seat: the union, the
# diff, the PR, the rules and the two trees) and writes a ballot there. A finding is posted
# on a majority of the seats; a verifier that does not finish abstains, so a finding short
# of that majority is held back.
# Every agent runs in its own sandbox (_sandbox.sh): its directory is the one place it can
# write, every input is read-only, and no credential is in reach. So $W itself, the seats
# of the others, the union and the run's own facts (rules.json, scope.json, prior.jsonl,
# pr_meta.json, written by fetch.sh before any agent ran) are the script's alone. After
# each phase, no process of it may be left running before any output is read; then the
# gate reads every file it needs once and decides from those bytes.
# ATOM_REVIEW_FINDERS and ATOM_REVIEW_VERIFIERS set the counts. Both default to 1 -- one
# finder and the refuter, the path before the panel -- until evals/ scores the panel
# against it (evals/README.md). The GLM server batches concurrent requests
# (RUNNER-SETUP.md), so a phase of several costs about the wall clock of one agent.
# >>> panel (_panel_test.sh extracts and runs this block)
LENSES=(
  "text and evidence: K1, K2, K5"
  "correctness, callers and bug class: K3, K8, K9 and families A-J"
  "default path, shared state, config and tests: K4, K6, K7, K10 and N"
)
NF="${ATOM_REVIEW_FINDERS:-1}"; NV="${ATOM_REVIEW_VERIFIERS:-1}"
for n in "$NF" "$NV"; do
  case "$n" in ''|*[!0-9]*|0) fail flow 2 "ATOM_REVIEW_FINDERS / ATOM_REVIEW_VERIFIERS must be a positive count, not '$n'" ;; esac
done
PANEL_NOTE="${ATOM_REVIEW_FINDERS_WHY:-}"
lens() {  # <k>: finder k's primary lens; one finder runs all of SKILL.md with none
  if [ "$NF" = 1 ]; then echo "all of SKILL.md, no primary lens"; else echo "${LENSES[$(( ($1 - 1) % 3 ))]}"; fi
}
# Seat k: the refuter alone for one seat; with more, a second family and the worker's own
# alternate (the second family first), so the panel mixes families whenever one exists.
SECOND="${ATOM_REVIEW_REFUTER_AGENT:-}"
if [ -z "$SECOND" ] && [ "$AGENT" = claude-glm ]; then
  SECOND="$AGENT_ROOT/.claude/skills/review-pr/refuter-kimi"
fi
seat_agent() {  # <k>
  if [ "$NV" = 1 ]; then echo "$REFUTER_BIN"
  elif [ -n "$SECOND" ] && [ $(( $1 % 2 )) = 1 ]; then echo "$SECOND"
  else echo "$AGENT"; fi
}
# What each agent's sandbox reported, and why a timeout happened: the script's, in $W.
SBX_DIR="$W/.sandbox"; mkdir -p "$SBX_DIR"
cause_of() { cat "$SBX_DIR/$1.cause" 2>/dev/null || echo agent; }
seed() {  # <dir>: a finder's own directory -- the fetched files copied, the two trees linked
  mkdir -p "$1"
  find "$W" -maxdepth 1 -type f -exec cp {} "$1/" \;
  for t in head merge-target; do
    if [ -d "$W/$t" ]; then ln -sfn "$W/$t" "$1/$t"; fi
  done
}
TREES=()
for t in head merge-target; do if [ -d "$W/$t" ]; then TREES+=("$W/$t"); fi; done
. "$SKILL/_sandbox.sh"
sandbox_for() {  # <own dir>: SBX for an agent that writes only there
  sandbox_argv "$1" "$W" "$AGENT_ROOT" "$ATOM_AGENT_TIMEOUT" ${TREES[@]+"${TREES[@]}"}
}
# Fail closed: no sandbox, no panel, nothing posted. Proven on a throwaway directory
# before any agent starts, so a box that cannot build one says so as an environment fault
# instead of retrying the agent as a backend error.
sandbox_env || fail env 9 "the agent sandbox has no environment to start from; the panel did not run and nothing is posted"
# GitHub, per phase: a live review's agents read CI runs and PR state (K1, K5) with the
# token the workflow names for them, its own read-only job token, which expires with the
# run (ATOM_AGENT_GH_TOKEN; unset by hand, so `gh` there has none). A replay's get none:
# GitHub answers as of today, and today is the answer being scored.
if [ -z "${ATOM_REVIEW_HEAD:-}" ] && [ -n "${ATOM_AGENT_GH_TOKEN:-}" ]; then
  SBX_ENV+=(GH_TOKEN="$ATOM_AGENT_GH_TOKEN")
fi
mkdir -p "$SBX_DIR/probe"
sandbox_for "$SBX_DIR/probe"
_sbx_err=$("${SBX[@]}" true 2>&1 3>/dev/null) \
  || fail env 9 "the agent sandbox (bubblewrap) could not be set up on this runner: ${_sbx_err:-bwrap failed}; the panel did not run and nothing is posted -- RUNNER-SETUP.md 'Agent sandbox'"
reaped() {  # <phase>: no process of that phase's sandboxes is left, or the run stops here
  sandbox_reaped "$SBX_DIR"/*.info \
    || fail flow 9 "a sandbox of the $1 outlived it; nothing it wrote is read and nothing is posted"
}
phase() {  # <label> -- refuse a phase the budget cannot fit, as run_agent refuses an attempt
  if [ $(( $(date +%s) + ATOM_AGENT_TIMEOUT )) -gt "$DEADLINE" ]; then
    AGENT_TIMEOUT_CAUSE=budget
    agent_fail "$1" 124 2
  fi
}
phase worker
say "finders ($NF)..."
pids=(); dirs=()
for k in $(seq 1 "$NF"); do
  d="$W/finder-$k"; seed "$d"; dirs+=("$d")
  LENS="$(lens "$k")" REVIEW_PROJ="$AGENT_ROOT" bash "$SKILL/render.sh" worker "$d" > "$SBX_DIR/finder-$k.prompt"
  sandbox_for "$d"
  run_agent "finder-$k" "$SBX_DIR/finder-$k.prompt" "$d/card.json" "$SBX_DIR/finder-$k" \
    "${SBX[@]}" "${WORKER_CMD[@]}" &
  pids+=("$!")
done
# A finder that did not finish keeps its place (an empty argument), so a finding's id
# carries the number of the finder that wrote it.
done_dirs=(); took=0; frc=0; fcause=""
for i in "${!pids[@]}"; do
  rc=0; wait "${pids[$i]}" || rc=$?
  if [ "$rc" -eq 0 ]; then
    done_dirs+=("${dirs[$i]}"); took=1
  else
    done_dirs+=(""); frc=$rc; why="failed"
    if [ "$rc" -eq 124 ]; then why="timed out"; fcause=$(cause_of "finder-$((i + 1))"); fi
    PANEL_NOTE="${PANEL_NOTE:+$PANEL_NOTE; }finder-$((i + 1)) $why"
  fi
done
reaped finders
AGENT_TIMEOUT_CAUSE="$fcause"
[ "$took" = 1 ] || agent_fail worker "$frc" 2
python3 "$SKILL/_panel.py" union "$W" "$PANEL_NOTE" "${done_dirs[@]}" \
  || fail flow 8 "union took no finder (the line above says why: a finder's card.json, steps.json or findings.jsonl, or the run's scope.json) -- see $W/panel.json and $W/finder-*/"

VERIFIERS=(); SEAT_NAMES=(); seats=()
if [ -s "$W/union.jsonl" ]; then
  phase verifier
  say "verifiers ($NV)..."
  pids=()
  for k in $(seq 1 "$NV"); do
    a="$(seat_agent "$k")"; VERIFIERS+=("$a"); name="v$k-$(basename "$a")"
    s=$(python3 "$SKILL/_panel.py" seat "$W" "$name") || fail flow 8 "could not make verifier seat $k"
    seats+=("$s"); SEAT_NAMES+=("$name")
    VOTER="$name" REVIEW_PROJ="$AGENT_ROOT" bash "$SKILL/render.sh" refuter "$s" > "$SBX_DIR/$name.prompt"
    sandbox_for "$s"
    run_agent "verifier $k" "$SBX_DIR/$name.prompt" "$s/ballot.jsonl" "$SBX_DIR/$name" \
      "${SBX[@]}" "$a" -p --dangerously-skip-permissions &
    pids+=("$!")
  done
  faults=0; vrc=0; vcause=""
  for i in "${!pids[@]}"; do
    rc=0; wait "${pids[$i]}" || rc=$?
    # An unfinished ballot is an abstention, not a partial vote.
    if [ "$rc" -ne 0 ]; then rm -f "${seats[$i]}/ballot.jsonl"; fi
    if [ "$rc" -eq 124 ]; then vcause=$(cause_of "${SEAT_NAMES[$i]}"); fi
    if [ "$rc" -ne 0 ] && [ "$rc" -ne 124 ]; then faults=$((faults + 1)); vrc=$rc; fi
  done
  reaped verifiers
  # No ballot at all: nothing can be posted. A fault among them is the backend's; only
  # timeouts is the budget's. Some ballots: a timeout only holds findings back.
  any=""
  for s in "${seats[@]}"; do if [ -f "$s/ballot.jsonl" ]; then any=1; fi; done
  if [ -z "$any" ]; then
    if [ "$faults" -gt 0 ]; then agent_fail verifier "$vrc" 3; fi
    AGENT_TIMEOUT_CAUSE="$vcause"; agent_fail verifier 124 3
  fi
fi
# <<< panel

# Who ran each seat, decided in the shell where no agent reports on itself. The card's
# Panel line (written by _panel.py) carries the same, with each verifier's name.
{ printf 'finders:   %s x %s\n' "$AGENT" "$NF"
  printf 'verifiers: %s\n' "${VERIFIERS[*]:-none (no finding to vote on)}"
  if [ "${#VERIFIERS[@]}" -eq 0 ]; then
    printf 'cross-family: n/a -- no verifier ran\n'
  elif printf '%s\n' "${VERIFIERS[@]}" | grep -qvxF -- "$AGENT"; then
    printf 'cross-family: YES\n'
  else
    printf 'cross-family: NO -- every verifier is the finders own entrypoint; point\n'
    printf '  ATOM_REVIEW_REFUTER_AGENT at a different model to restore it.\n'
  fi
} > "$W/agents.txt"

# 4) gates + collect (call the python directly; no thin shell wrappers)
say "gates..."
# errexit is on: a bare call exits here on a red gate, and the EXIT trap then reports "exited
# unexpectedly with no classified failure" -- while the output right above it says exactly which
# gate went red. Classify it instead, and name the gate, so the notice is actionable: a red gate
# is a review that was withheld on purpose, and re-running the worker usually clears it.
# The gate is told the seats this script launched; it reads each of their ballots once.
rc=0; python3 "$SKILL/_gates.py" "$W" ${SEAT_NAMES[@]+"${SEAT_NAMES[@]}"} | tee "$W/gates.out" || rc=${PIPESTATUS[0]}
if [ "$rc" -ne 0 ]; then
  # `|| true` is not optional: a pipeline that finds nothing returns non-zero under pipefail,
  # and a command substitution that fails is a fatal assignment under errexit -- the same trap
  # this block exists to fix. The red lines are the ones carrying `exit=`.
  # `!seen[$2]++` because a gate can red on more than one line, and "card,card,ledger" tells a
  # reader less than "card,ledger" does.
  red=$(awk '/exit=/ && !seen[$2]++ {print $2}' "$W/gates.out" 2>/dev/null | paste -sd, - || true)
  fail flow 7 "the review was withheld by the ${red:-?} gate -- the card did not meet the bar, which is usually cleared by running it again; re-comment to retry"
fi
say "collect..."
python3 "$SKILL/_collect.py" "$W"

# Clean up the scratch WORK dir + its worktrees on success (set -e keeps it on failure for debug).
for wt in "$W/merge-target" "$W/head"; do [ -d "$wt" ] && git -C "$PROJ" worktree remove --force "$wt" 2>/dev/null || true; done
rm -rf "$W"
git -C "$PROJ" worktree prune 2>/dev/null || true

say "done. report in $SKILL/reports/PR-$PR/ (uncommitted, unpublished)"
