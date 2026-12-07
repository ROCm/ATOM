# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# run_one.sh's parts, as functions: run_one.sh sources this file first and calls them
# in order, and selftest.sh, _panel_test.sh and _fetchfail_test.sh source it and call
# the same functions with their collaborators (say, fail, curl, an agent) stubbed. Each
# function reads and sets run_one.sh's globals
# (W, SKILL, PROJ, AGENT_ROOT, DEADLINE, ...), as the inline code it was did.

# The knobs' defaults, set when this file is sourced: before anything else in
# run_one.sh, and in every harness that sources it (preflight.sh included).
: "${ATOM_RUN_BUDGET:=7200}"      # 120 min, under the job's timeout-minutes of 150
: "${ATOM_AGENT_TIMEOUT:=2400}"   # 40 min per agent attempt; one default, read everywhere below
# The headless Claude Code entrypoint every agent runs. A runner whose agent needs a
# wrapper names it in its .env (RUNNER-SETUP.md section 2); nothing here names one.
: "${ATOM_REVIEW_AGENT:=claude}"

. "$(dirname "${BASH_SOURCE[0]}")/_sandbox.sh"

# GUARANTEE a responsible person is always identified: any non-zero exit OR a signal kill (a
# cancel or the job's timeout sends TERM, which skips a plain EXIT trap) that did NOT classify
# itself still leaves a status (STATUS) so _notify.py routes it -- to the bot owner (flow) for
# triage -- instead of dying silently. run_traps sets both traps, for run_one.sh and for
# _panel_test.sh's runs that are killed mid-panel.
# "see the job log" is the one thing this must not say silently: the log is where the reader
# already is. An unclassified exit used to write STATUS and print nothing, so a run that died
# inside the fetch pipeline ended the log mid-sentence after "fetch..." with no line saying so.
# Ending the run's jobs and agents is not theirs: run_one.sh runs as a run (_run.sh),
# whose holder stops every unit of it by cgroup once this ends, or when it is stopped
# (this TERM trap is how), and a run SIGKILLed has its slice stopped by the next run's
# start (sandbox_sweep).
_on_exit() { local ec=$?; if [ "$ec" -ne 0 ] && [ ! -f "$STATUS" ]; then printf "flow\trun_one exited unexpectedly (code %s) with no classified failure -- see the job log\n" "$ec" > "$STATUS"; echo "run_one exited unexpectedly (code $ec) with no classified failure -- the last line above is where it stopped" >&2; fi; _drop_worktrees; return 0; }
# run_one.sh outside its run holds the run's _run.sh as its child (RUN_PID), which a
# background child's ignored INT would never reach: a signal is passed on as TERM, and
# the run waited for, its status its own.
# What signals run_one.sh is the workflow: a cancelled run, or the job's timeout-minutes
# reached (INT, then TERM, to the step's pid). An agent's own timeout never does: it is
# _sandbox_run.py's, recorded as the attempt's outcome (run_agent, agent_fail).
_on_signal() { if [ -n "${RUN_PID:-}" ]; then kill -TERM "$RUN_PID" 2>/dev/null || true; while kill -0 "$RUN_PID" 2>/dev/null; do wait "$RUN_PID" || true; done; fi; [ -f "$STATUS" ] || { printf "flow\trun_one was stopped by a signal: the workflow run was cancelled, or the job reached its timeout-minutes -- see the job log\n" > "$STATUS"; echo "run_one was stopped by a signal: the workflow run was cancelled, or the job reached its timeout-minutes" >&2; }; _drop_worktrees; exit 143; }
# Keeping WORK on failure is deliberate (_run.sh, which made it, removes it whole only
# when the run succeeded) -- a human paged about a failure needs steps.json and card.md to
# see what the run actually produced. What is dropped is what git can make again: the
# merge target, the one git worktree under it, whose registration in $PROJ nothing else
# prunes on a failure path (on a long-lived self-hosted runner shared with aiter's bot,
# that grows without bound), and the head images, a plain directory of the head's blobs
# (head_images). The ~200K of text artifacts (not reproducible) stay.
_drop_worktrees() {
  [ -n "${W:-}" ] || return 0
  if [ -d "$W/merge-target" ]; then
    git -C "$PROJ" worktree remove --force "$W/merge-target" 2>/dev/null || true
  fi
  git -C "$PROJ" worktree prune 2>/dev/null || true
  rm -rf "$W/head"
}
run_traps() {
  trap _on_exit EXIT
  trap _on_signal TERM INT
}

# Fail fast if check_prompts.py refuses. Drift is two of its checks; the rest guard the
# wiring around the review -- the run budget, OWNERS, the runner label, the workflow's
# grants. Its whole output goes to the log, where it names the check that refused (it
# happened: aiter#8255's review aborted on 2026-11-19 with "prompts drifted" against a
# tree whose prompts were verbatim-identical to SKILL.md, the real reason sent to
# /dev/null); the failure says where to read it, and nothing here reads it.
prompt_gate() {
  python3 "$SKILL/check_prompts.py" >&2 \
    || fail flow 4 "check_prompts.py refused; which check, and why, is its output just above (exit $?)"
}

# preflight.sh's check_prompts line: green, or red with all it said. Counts in ok / bad.
preflight_prompts() {  # <skill dir>
  local rc=0 out
  out="$(python3 "$1/check_prompts.py" 2>&1)" || rc=$?
  if [ "$rc" -eq 0 ]; then
    echo "  ✅ check_prompts.py passes (prompts verbatim, guards wired)"; ok=$((ok+1))
  else
    echo "  ❌ check_prompts.py refused (exit $rc); what it said:"
    printf '%s\n' "$out"
    bad=$((bad+1))
  fi
}

# Model-backend health gate: a review is worthless if the backend is down, and a dead one
# otherwise hangs ~40s per agent call and dies silently mid-review. When the runner names an
# endpoint of its own (ANTHROPIC_BASE_URL: a self-hosted backend or a gateway), deep-probe it
# with a REAL 1-token inference -- not the shallow /health, which stays green while inference
# is wedged -- and fail fast with a clear signal. With ANTHROPIC_BASE_URL unset the agent talks
# to Claude Code's default endpoint, api.anthropic.com, with a credential Claude Code holds
# itself (an API key or its own login) that this script has no copy of: nothing is probed
# there, and an agent's failure is classified as any other (agent_fail).
# The model the probe names is ANTHROPIC_MODEL, the one the agent sends too; unset, the
# first the endpoint itself lists at /v1/models (probe_model), so no model name is assumed
# here; an endpoint that lists none gets requests naming none, which an OpenAI-compatible
# server serving one model answers, and which otherwise end as a probe failure saying so.
model_probe() {
  if [ -n "${ANTHROPIC_BASE_URL:-}" ]; then
    say "model backend health probe..."
    _probe_t0=$(date +%s)
    # ANTHROPIC_BASE_URL names where to reach the backend, not what shape it speaks: a
    # self-hosted one is usually OpenAI-compatible (/v1/chat/completions, tried first,
    # below), but a gateway may serve the Anthropic shape (/v1/messages, its own headers)
    # behind this same var. Forward any gateway-specific headers the operator configured
    # (ANTHROPIC_CUSTOM_HEADERS, "Name: value, Name2: value2" -- same format Claude Code
    # itself reads) to every request.
    _hdrs=(-H 'Content-Type: application/json')
    if [ -n "${ANTHROPIC_CUSTOM_HEADERS:-}" ]; then
      while IFS= read -r _h; do
        [ -n "$_h" ] && _hdrs+=(-H "$_h")
      done < <(printf '%s' "$ANTHROPIC_CUSTOM_HEADERS" | tr ',' '\n' | sed 's/^ *//')
    fi
    _anth=(-H "x-api-key: ${ANTHROPIC_API_KEY:-}" -H 'anthropic-version: 2023-06-01')
    _model=${ANTHROPIC_MODEL:-$(probe_model)}
    _code=$(curl -s -m "${ATOM_MODEL_PROBE_TIMEOUT:-30}" --noproxy '*' \
      "$ANTHROPIC_BASE_URL/v1/chat/completions" "${_hdrs[@]}" \
      -d "$(probe_body "$_model")" -o /dev/null -w '%{http_code}' 2>/dev/null || true)
    _code2=""
    if [ "$_code" != "200" ]; then
      _code2=$(curl -s -m "${ATOM_MODEL_PROBE_TIMEOUT:-30}" --noproxy '*' \
        "$ANTHROPIC_BASE_URL/v1/messages" "${_hdrs[@]}" "${_anth[@]}" \
        -d "$(probe_body "$_model")" -o /dev/null -w '%{http_code}' 2>/dev/null || true)
      [ "$_code2" = "200" ] && _code="$_code2"
    fi
    if [ "$_code" != "200" ]; then
      probe_failed "$_code" "$_code2"
    else
      say "model backend ok${_model:+ ($_model)}"
      # Backend-slow fallback: one token this slow means several concurrent finders would not
      # finish inside the budget, so this run uses one finder, and the card says so.
      _probe_s=$(( $(date +%s) - _probe_t0 ))
      if [ "$_probe_s" -gt "${ATOM_SLOW_PROBE_S:-15}" ] && [ "${ATOM_REVIEW_FINDERS:-1}" != 1 ]; then
        say "the model backend took ${_probe_s}s for one token -- one finder this run"
        ATOM_REVIEW_FINDERS=1
        ATOM_REVIEW_FINDERS_WHY="backend slow: one token took ${_probe_s}s"
      fi
    fi
  fi
}

# The first model id the endpoint lists (GET /v1/models: `data[0].id`, in the OpenAI and
# the Anthropic shape alike), read by json; nothing when it lists none or does not answer.
probe_model() {
  curl -s -m "${ATOM_MODEL_PROBE_TIMEOUT:-30}" --noproxy '*' "$ANTHROPIC_BASE_URL/v1/models" \
    "${_hdrs[@]}" "${_anth[@]}" 2>/dev/null \
    | python3 -I -c '
import json, sys
try:
    listed = json.load(sys.stdin)
except ValueError:
    sys.exit(0)
data = listed.get("data") if isinstance(listed, dict) else None
first = data[0] if isinstance(data, list) and data else None
if isinstance(first, dict) and isinstance(first.get("id"), str):
    print(first["id"])
'
}

# A one-token request, as JSON, naming <model> (none when empty); one body serves both
# shapes: each reads `model`, `messages` and `max_tokens` alike.
probe_body() {  # <model>
  python3 -I -c '
import json, sys
body = {"messages": [{"role": "user", "content": "ping"}], "max_tokens": 1}
if sys.argv[1]:
    body["model"] = sys.argv[1]
print(json.dumps(body))
' "$1"
}

# A probe neither shape answered 200, classified by what came back on the two (curl's
# %{http_code}: 000 when no HTTP answer came, a connection refused or the timeout):
#   - no answer or a 5xx on either: the backend is down or wedged -- model, its owner's;
#   - else a 401 or 403 on either: the endpoint refused the probe's credential -- env,
#     the runner's ANTHROPIC_API_KEY / ANTHROPIC_CUSTOM_HEADERS;
#   - else any other status (a 404 on both shapes among them): the endpoint answered
#     and serves neither request -- env, the runner's ANTHROPIC_BASE_URL / ANTHROPIC_MODEL.
#     A 404 on both is no longer let through: the agents send the Anthropic shape the
#     probe just saw refused, so the run would fail later, as a backend fault paging the
#     model owner.
probe_failed() {  # <OpenAI-shape code> <Anthropic-shape code>
  local seen="'$1' / '$2'"
  case " $1 $2 " in
    *" 000 "*|*" 5"[0-9][0-9]" "*|"  "*|*"  ")
      fail model 5 "model backend unavailable at $ANTHROPIC_BASE_URL: the deep inference probe got no answer or a server error (OpenAI / Anthropic shape: $seen)" ;;
    *" 401 "*|*" 403 "*)
      fail env 5 "the model endpoint $ANTHROPIC_BASE_URL refused the probe's credential (OpenAI / Anthropic shape: $seen) -- check ANTHROPIC_API_KEY and ANTHROPIC_CUSTOM_HEADERS in the runner .env" ;;
  esac
  fail env 5 "the model endpoint $ANTHROPIC_BASE_URL answered but served neither probe (OpenAI / Anthropic shape: $seen; model: ${_model:-none named, the endpoint lists none}) -- check ANTHROPIC_BASE_URL and ANTHROPIC_MODEL in the runner .env"
}

# A file whose text the PR or an agent controls, in the job log: between GitHub's
# ::stop-commands:: and the random token that resumes them, so no line of it is a
# workflow command (::error, ::add-mask, ::stop-commands of its own, ...), whatever it
# holds. Every such text reaches the log only through this; what an agent printed
# never does (run_agent).
log_untrusted() {  # <file>
  local tok
  tok=$(od -An -N16 -tx1 /dev/urandom | tr -d ' \n')
  echo "::stop-commands::$tok"
  cat "$1"
  # On a line of its own, whether or not the file ends in a newline.
  printf '\n::%s::\n' "$tok"
}

# 1) fetch (the skill's own Step-1 fetcher) into the run's WORK dir, W -- the directory
# _run.sh made for the run, whose name is the run's id -- and named to it (REVIEW_WORK):
# where the run is is known before fetch.sh says anything. What it prints -- the PR's
# own text among it: comments, paths, conflicted file names -- goes to $W/fetch.out, and
# to the log only through log_untrusted.
fetch_work() {
  say "fetch..."
  W="$REVIEW_PR_RUN_DIR"
  # errexit must not win here: a failing fetch is classified below, never an exit with
  # no status.
  local rc=0
  (cd "$PROJ" && export REVIEW_WORK="$W" && with_fetch_token bash "$SKILL/fetch.sh" "$PR" "$REPO") > "$W/fetch.out" 2>&1 || rc=$?
  log_untrusted "$W/fetch.out"
  [ "$rc" -eq 0 ] || fetch_failed "$rc"
}

# with_fetch_token <command...>: run it on the token fetch.sh fetches with -- run_one.sh's
# GH_FALLBACK_TOK where it took one (gh's own login failed), else the environment's own
# (the job's GH_TOKEN). fetch.sh and every question about its quota go through here, so
# the quota asked is always the quota fetch.sh spent.
with_fetch_token() {
  if [ -n "$GH_FALLBACK_TOK" ]; then
    GH_TOKEN="$GH_FALLBACK_TOK" GITHUB_TOKEN="$GH_FALLBACK_TOK" "$@"
  else
    "$@"
  fi
}

# A head already reviewed (scope.json `reviewed`, _scope.reviewed: the bot's newest
# review is on it) runs no agent: decided once, here, before any starts. _publish.py
# asks the same rule again before it posts. The run's end is recorded (_collect.py
# reviewed: reports/PR-<pr>/reviewed.json), so _publish.py tells it from a run that made
# no verdict. Exits 0: nothing failed, nothing is new.
reviewed_stop() {
  local seen
  seen=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["reviewed"] is True)' "$W/scope.json") \
    || fail flow 8 "scope.json does not say whether this head was already reviewed -- see $W/fetch.out"
  if [ "$seen" = True ]; then
    python3 "$SKILL/_collect.py" reviewed "$W" \
      || fail flow 8 "this head is already reviewed, and that could not be recorded for _publish.py -- see the line above"
    say "this head is already reviewed: ${ATOM_BOT_LOGIN:-the bot}'s newest review is on it; no agent runs and nothing is posted"
    exit 0
  fi
}

# Where the agents run, AGENT_ROOT. A replay (ATOM_REVIEW_HEAD) runs them in the
# repository fetch.sh built for it, $W/repo: only the objects of the replayed head, the
# base tip of that time and the heads its kept reviews read, no remote, no FETCH_HEAD,
# this skill and REVIEW.md copied in -- nothing of the checkout this runs from (later
# branches, today's main, the skill's eval cases). A replay without it runs nothing. A
# live review runs them in the checkout.
agent_root() {
  if [ -z "${ATOM_REVIEW_HEAD:-}" ]; then AGENT_ROOT="$PROJ"; return 0; fi
  [ -d "$W/repo/.git" ] \
    || fail flow 1 "a replay (ATOM_REVIEW_HEAD) has no repository of its own at $W/repo, so its agents would work in the checkout; nothing ran"
  AGENT_ROOT="$W/repo"
}

# rate_limit <jq path>: one number of GitHub's own account of fetch.sh's token's quota
# (with_fetch_token), or ''. /rate_limit does not itself count against the quota, so it
# answers while it is spent.
rate_limit() {
  local v
  v=$(with_fetch_token gh api rate_limit --jq "$1" 2>/dev/null) || v=""
  case "$v" in ''|*[!0-9]*) echo "" ;; *) echo "$v" ;; esac
}

# Name the cause the runner can act on, from GitHub's quota as GitHub reports it, not from
# what fetch.sh printed. "check gh auth/token" sends someone hunting a broken credential
# when the credential is fine and a quota is empty -- that one resets on a clock and the
# only correct response is to wait and re-run.
fetch_failed() {  # <fetch.sh's exit code>
  local cl gl cr gr rs mins
  cl=$(rate_limit .resources.core.limit); gl=$(rate_limit .resources.graphql.limit)
  cr=$(rate_limit .resources.core.remaining); gr=$(rate_limit .resources.graphql.remaining)
  rs=$(rate_limit '[.resources.core.reset, .resources.graphql.reset] | min')
  # An authenticated account gets 5000/5000. 60 core with 0 graphql is the profile GitHub
  # leaves on an account it has restricted, and waiting does not change it -- telling someone
  # to come back in 40 minutes would send them to wait for something that never arrives.
  if [ "$cl" = 60 ] && [ "$gl" = 0 ]; then
    fail env 1 "GitHub is not throttling this bot, it has restricted the account: an authenticated token gets 5000 API calls an hour and this one is capped at 60 with GraphQL disabled entirely. Waiting will not clear it -- the account needs to be unflagged with GitHub, or the bot needs a different one. Nothing about this PR was examined."
  fi
  if [ "$cr" = 0 ] || [ "$gr" = 0 ]; then
    # Say the minute; the vague form only when the reset time cannot be read.
    if [ -n "$rs" ]; then
      mins=$(( (rs - $(date +%s) + 59) / 60 )); [ "$mins" -lt 1 ] && mins=1
      fail env 1 "GitHub's API quota for this bot is spent (the token is fine) -- it refills at $(date -u -d "@$rs" '+%H:%M UTC'), in about ${mins} min; re-comment then. Nothing about this PR was examined."
    fi
    fail env 1 "GitHub's API quota for this bot is spent (the token is fine) -- it refills on GitHub's own clock, within the hour; re-comment then. Nothing about this PR was examined."
  fi
  fail env 1 "fetch.sh failed (exit $1), its output is above ($W/fetch.out) -- check gh auth/token, network, git and disk on the runner"
}

# The model backend can be slow or time out on a shared box. Give each agent ATOM_AGENT_TIMEOUT
# (default 2400s / 40min), enforced by _sandbox_run.py outside the agent's sandbox. What
# happened to an attempt is its sandbox's outcome record (<status file>, _sandbox_run.py
# `outcome`), never its exit code, which the agent and every layer between can set:
# `agent:<code>` the agent exited with that code; `timeout`; `setup` (the sandbox did not
# start the agent, failed while it ran, or did not copy its directory back: the runner's);
# `killed` (_sandbox_run.py itself ended while the agent ran: the scope's OOM kill past
# ATOM_SANDBOX_MEMORY, or the run being killed). Only an agent's own failure is retried, up to
# ATOM_REVIEW_RETRIES (default 2) attempts -- a slow generation is slow again, and a
# sandbox the same on a retry -- and an attempt succeeds when the agent exited 0 and left
# a non-empty output file.
run_agent() {  # <label> <prompt-file> <out-file> <cause file> <state dir> <status file> <cmd...>
  # The agents of a phase run in background subshells, where a variable set here is lost:
  # the class of a failure goes to <cause file> for the caller to read (cause_of). In
  # <state dir>, what attempt n's sandbox and agent printed goes to <n>.log: never to the
  # job log, where a line an agent prints could be a workflow command (::error, ...).
  local label="$1" pf="$2" out="$3" cause="$4" st="$5" status="$6"; shift 6
  local n=0 max="${ATOM_REVIEW_RETRIES:-2}" class
  mkdir -p "$st"
  while :; do
    # Never start an attempt for a run that is over: a job left behind by a run
    # SIGKILLed between attempts (its holder's unit gone, _run.sh) starts nothing.
    if ! run_live; then
      printf 'killed\n' > "$cause"
      say "$label: the run is over (its unit is not active); no attempt started"; return 1
    fi
    # Never start an attempt that cannot finish inside the run budget. The job cap would kill it
    # mid-flight, and a run killed there dies with no classified status at all.
    if [ $(( $(date +%s) + ${ATOM_AGENT_TIMEOUT} )) -gt "$DEADLINE" ]; then
      printf 'budget\n' > "$cause"
      say "$label: not enough run budget left to start an attempt"; return 1
    fi
    n=$((n + 1)); rm -f "$out" "$status"
    # exec: the sandbox's runner is this shell's own child, and dies with it
    # (_sandbox_run.py step 0); no subshell is left between them to outlive a kill.
    (cd "$AGENT_ROOT" && exec "$@" "$(cat "$pf")" >"$st/$n.log" 2>&1) || true
    # Whatever of the attempt's scope is left is ended before the next takes its name.
    if [ -n "${SBX_UNIT:-}" ]; then sandbox_end "$SBX_UNIT"; fi
    class=$(sandbox_outcome "$status")
    if [ "$class" = agent:0 ] && [ -s "$out" ]; then return 0; fi
    case "$class" in
      agent:*) ;;
      *) printf '%s\n' "$class" > "$cause"
         say "$label: $class ($st/$n.log) -- not retried"; return 1 ;;
    esac
    if [ "$n" -ge "$max" ]; then
      printf 'agent\n' > "$cause"
      say "$label failed after $max attempts (model backend error?)"; return 1
    fi
    say "$label attempt $n failed ($class, transient?); retrying in $((n * 10))s"; sleep $((n * 10))
  done
}

# Triage an agent failure by its class (run_agent's cause). A timeout is this pipeline's own
# budget, not a backend fault, so it routes to flow -- a review that needs longer must never
# page the model owner. Nor does a sandbox that failed (the runner's: env) or one killed
# while its agent ran (the agent's memory, or the run itself: flow).
agent_fail() {  # <label> <class> <exit-code-for-a-backend-fault>
  case "$2" in
    budget)
      fail flow 6 "the $1 never started: ATOM_RUN_BUDGET=${ATOM_RUN_BUDGET}s for the whole run was already spent. Raising ATOM_AGENT_TIMEOUT makes this refusal fire sooner, not later -- raise the budget and the job's timeout-minutes together" ;;
    timeout)
      fail flow 6 "the $1 did not finish within ATOM_AGENT_TIMEOUT=${ATOM_AGENT_TIMEOUT}s, so the review is withheld (nothing unverified is posted); the backend answered normally -- raise it in the runner .env and re-comment to retry" ;;
    setup)
      fail env 9 "the $1's sandbox did not start it, failed while it ran, or did not copy its directory back (the reason is in its log under .sandbox/); not a backend fault, not retried, and nothing is posted -- RUNNER-SETUP.md 'Agent sandbox'" ;;
    killed)
      fail flow 6 "the $1's sandbox was killed while it ran: past its ATOM_SANDBOX_MEMORY bound (an OOM kill takes the whole scope), or the run itself was stopped; not a backend fault, not retried, and nothing is posted" ;;
  esac
  fail model "$3" "the $1 failed -- the model backend errored or returned nothing"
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
# write, and no credential is in reach. So $W itself, the seats of the others, the union
# and the run's own facts (rules.json, scope.json, prior.jsonl, pr_meta.json, written by
# fetch.sh before any agent ran) are the script's alone; the copies in an agent's
# directory are its own to read, and nothing reads them back. When an agent's run returns,
# no process of its sandbox is left (_sandbox.sh: its pid namespace is gone, and the host's
# copy of its directory was never in its reach); the gate reads every file it needs once
# and decides from those bytes.
# ATOM_REVIEW_FINDERS and ATOM_REVIEW_VERIFIERS set the counts. Both default to 1 -- one
# finder and the refuter, the path before the panel -- until evals/ scores the panel
# against it (evals/README.md). A self-hosted model server batches concurrent requests
# (RUNNER-SETUP.md), so a phase of several costs about the wall clock of one agent.
lens() {  # <k>: finder k's primary lens; one finder runs all of SKILL.md with none
  if [ "$NF" = 1 ]; then echo "all of SKILL.md, no primary lens"; else echo "${LENSES[$(( ($1 - 1) % 3 ))]}"; fi
}

second_agent() {  # the second family's entrypoint: ATOM_REVIEW_REFUTER_AGENT (the
  # runner's .env), else none -- which entrypoint is another family is configuration
  echo "${ATOM_REVIEW_REFUTER_AGENT:-}"
}

seat_agent() {  # <k>
  if [ "$NV" = 1 ]; then echo "$REFUTER_BIN"
  elif [ -n "$SECOND" ] && [ $(( $1 % 2 )) = 1 ]; then echo "$SECOND"
  else echo "$AGENT"; fi
}

cause_of() { cat "$SBX_DIR/$1.cause" 2>/dev/null || echo agent; }

# The directories of WORK an agent reads and never writes: the head's files, the merge
# target and the CI evidence (fetch.sh), each linked into its directory and bound
# read-only into its sandbox.
READ_TREES=(head merge-target ci)

seed() {  # <dir>: a finder's own directory -- the fetched files copied, READ_TREES linked
  mkdir -p "$1"
  find "$W" -maxdepth 1 -type f -exec cp {} "$1/" \;
  for t in "${READ_TREES[@]}"; do
    if [ -d "$W/$t" ]; then ln -sfn "$W/$t" "$1/$t"; fi
  done
}

sandbox_for() {  # <own dir>: SBX for an agent that writes only there
  sandbox_argv "$1" "$AGENT_ROOT" "$ATOM_AGENT_TIMEOUT" ${TREES[@]+"${TREES[@]}"}
}

phase() {  # <label> -- refuse a phase the budget cannot fit, as run_agent refuses an attempt
  if [ $(( $(date +%s) + ATOM_AGENT_TIMEOUT )) -gt "$DEADLINE" ]; then
    agent_fail "$1" budget 2
  fi
}

run_panel() {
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
  # Seat k: the refuter alone for one seat; with more, a second family and the worker's own
  # alternate (the second family first), so the panel mixes families whenever one exists.
  SECOND="$(second_agent)"
  # What each agent's sandbox reported and printed (SBX_DIR/<agent>/) and why a timeout
  # happened (SBX_DIR/<agent>.cause): the script's, in $W.
  SBX_DIR="$W/.sandbox"; mkdir -p "$SBX_DIR"
  # Every agent's scope is in the run's slice, and ends with the run (_run.sh).
  run_live || fail flow 9 "the panel is not in a live run (run_one.sh runs as one, through _run.sh); no agent starts outside one"
  TREES=()
  for t in "${READ_TREES[@]}"; do if [ -d "$W/$t" ]; then TREES+=("$W/$t"); fi; done
  # Fail closed: no sandbox, no panel, nothing posted. Proven on a throwaway directory
  # before any agent starts, so a box that cannot build one says so as an environment fault
  # instead of retrying the agent as a backend error.
  sandbox_env || fail env 9 "the agent sandbox has no environment to start from; the panel did not run and nothing is posted"
  # GitHub, per phase: a live review's agents read PR state on api.github.com (K1) with
  # the token the workflow names for them, its own read-only job token, which expires with
  # the run (ATOM_AGENT_GH_TOKEN; unset by hand, so `gh` there has none); the CI evidence
  # they read is fetch.sh's, in WORK/ci. A replay's get no token and no GitHub: GitHub
  # answers as of today, and today is the answer being scored.
  if [ -z "${ATOM_REVIEW_HEAD:-}" ] && [ -n "${ATOM_AGENT_GH_TOKEN:-}" ]; then
    SBX_ENV+=(GH_TOKEN="$ATOM_AGENT_GH_TOKEN")
  fi
  # Every agent's network is a namespace of its own whose only ways out are the model
  # endpoint and, live, api.github.com:443 (_sandbox.sh sandbox_exits): no prompt is what
  # keeps it from the rest.
  _mode=live; if [ -n "${ATOM_REVIEW_HEAD:-}" ]; then _mode=replay; fi
  if ! sandbox_exits "$_mode" 2> "$SBX_DIR/exits.err"; then
    fail env 9 "the agents reach no network but the model endpoint (ANTHROPIC_BASE_URL, else api.anthropic.com) and, live, api.github.com, and ANTHROPIC_BASE_URL names none they can be given ($(cat "$SBX_DIR/exits.err")); nothing ran -- RUNNER-SETUP.md 'Agent sandbox'"
  fi
  mkdir -p "$SBX_DIR/probe"
  sandbox_for "$SBX_DIR/probe"
  # In this shell, which built SBX (sandbox_argv), not a command substitution's.
  sandbox_ok true 2> "$SBX_DIR/probe.err" \
    || { _sbx_err=$(cat "$SBX_DIR/probe.err"); fail env 9 "the agent sandbox (bubblewrap) could not be set up on this runner: ${_sbx_err:-bwrap failed}; the panel did not run and nothing is posted -- RUNNER-SETUP.md 'Agent sandbox'"; }
  # Each agent this run can launch must start inside it too, as preflight.sh checks: one
  # that cannot is the runner's setup (where it is installed, its limits), not the backend.
  _agents=("$AGENT" "$REFUTER_BIN")
  if [ "$NV" != 1 ] && [ -n "$SECOND" ]; then _agents+=("$SECOND"); fi
  for _a in "${_agents[@]}"; do
    sandbox_ok "$_a" --version >/dev/null 2>&1 \
      || fail env 9 "the agent $_a does not start inside its sandbox on this runner; the panel did not run and nothing is posted -- RUNNER-SETUP.md 'Agent sandbox' (ATOM_SANDBOX_RO, the ATOM_SANDBOX_* limits)"
  done
  phase worker
  say "finders ($NF)..."
  pids=(); dirs=()
  for k in $(seq 1 "$NF"); do
    d="$W/finder-$k"; seed "$d"; dirs+=("$d")
    # steps.json with every key and entry union asks for, empty (_panel.skeleton).
    python3 "$SKILL/_panel.py" skeleton "$W" "$d" \
      || fail flow 8 "could not write the finders' steps.json skeleton (the line above says why)"
    LENS="$(lens "$k")" REVIEW_PROJ="$AGENT_ROOT" bash "$SKILL/render.sh" worker "$d" > "$SBX_DIR/finder-$k.prompt"
    # The sandbox is built in the background job that runs it (sandbox_argv).
    { sandbox_for "$d" &&
      run_agent "finder-$k" "$SBX_DIR/finder-$k.prompt" "$d/card.json" \
        "$SBX_DIR/finder-$k.cause" "$SBX_DIR/finder-$k" "$SBX_STATUS" \
        "${SBX[@]}" "${WORKER_CMD[@]}"; } &
    pids+=("$!")
  done
  # A finder that did not finish keeps its place (an empty argument), so a finding's id
  # carries the number of the finder that wrote it.
  done_dirs=(); took=0; fclass=""
  for i in "${!pids[@]}"; do
    rc=0; wait "${pids[$i]}" || rc=$?
    if [ "$rc" -eq 0 ]; then
      done_dirs+=("${dirs[$i]}"); took=1
    else
      done_dirs+=(""); fclass=$(cause_of "finder-$((i + 1))")
      case "$fclass" in
        timeout|budget) why="timed out" ;;
        setup) why="had no sandbox" ;;
        killed) why="was killed" ;;
        *) why="failed" ;;
      esac
      PANEL_NOTE="${PANEL_NOTE:+$PANEL_NOTE; }finder-$((i + 1)) $why"
    fi
  done
  [ "$took" = 1 ] || agent_fail worker "$fclass" 2
  # What union says quotes what the finders wrote: to the log through log_untrusted.
  rc=0; python3 "$SKILL/_panel.py" union "$W" "$PANEL_NOTE" "${done_dirs[@]}" > "$W/union.out" 2>&1 || rc=$?
  log_untrusted "$W/union.out"
  [ "$rc" -eq 0 ] \
    || fail flow 8 "union took no finder (the lines above say why: a finder's card.json, steps.json or findings.jsonl, or the run's scope.json) -- see $W/panel.json and $W/finder-*/"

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
      { sandbox_for "$s" &&
        run_agent "verifier $k" "$SBX_DIR/$name.prompt" "$s/ballot.jsonl" \
          "$SBX_DIR/$name.cause" "$SBX_DIR/$name" "$SBX_STATUS" \
          "${SBX[@]}" "$a" -p --dangerously-skip-permissions; } &
      pids+=("$!")
    done
    fault=""; timed=""
    for i in "${!pids[@]}"; do
      rc=0; wait "${pids[$i]}" || rc=$?
      [ "$rc" -eq 0 ] && continue
      # An unfinished ballot is an abstention, not a partial vote.
      rm -f "${seats[$i]}/ballot.jsonl"
      vclass=$(cause_of "${SEAT_NAMES[$i]}")
      case "$vclass" in timeout|budget) timed="$vclass" ;; *) fault="$vclass" ;; esac
    done
    # No ballot at all: nothing can be posted. A fault among them is named; only
    # timeouts is the budget's. Some ballots: a timeout only holds findings back.
    any=""
    for s in "${seats[@]}"; do if [ -f "$s/ballot.jsonl" ]; then any=1; fi; done
    if [ -z "$any" ]; then agent_fail verifier "${fault:-$timed}" 3; fi
  fi
}

# 4) the gate, then collect. It reads every file it decides from once and says why in its
# output, which goes to gates.out (_collect.py archives it) and, through log_untrusted (it
# quotes the PR's paths and the finders' text), to the log; red is a review withheld on
# purpose, classified here, or the EXIT trap would call it unexpected. It is told the
# seats this script launched.
gate_and_collect() {
  say "gate..."
  rc=0; python3 "$SKILL/_panel.py" gate "$W" ${SEAT_NAMES[@]+"${SEAT_NAMES[@]}"} > "$W/gates.out" 2>&1 || rc=$?
  log_untrusted "$W/gates.out"
  if [ "$rc" -ne 0 ]; then
    fail flow 7 "the review was withheld by the gate; why is its output just above (gates.out); re-comment to retry"
  fi
  say "collect..."
  python3 "$SKILL/_collect.py" "$W"
}
