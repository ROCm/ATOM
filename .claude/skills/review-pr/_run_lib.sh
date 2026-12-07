# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# run_one.sh's parts, as functions: run_one.sh sources this file first and calls them
# in order, and _panel_test.sh sources it and calls the same functions with their
# collaborators (say, fail, an agent) stubbed. Each
# function reads and sets run_one.sh's globals (W, SKILL, PROJ, AGENT_ROOT, DEADLINE, ...).

# The knobs' defaults, set when this file is sourced.
: "${ATOM_RUN_BUDGET:=7200}"      # 120 min, under the job's timeout-minutes of 150
: "${ATOM_AGENT_TIMEOUT:=2400}"   # 40 min per agent attempt; one default, read everywhere below
# The headless Claude Code entrypoint every agent runs. A runner whose agent needs a
# wrapper names it in its .env (RUNNER-SETUP.md section 2); nothing here names one.
: "${ATOM_REVIEW_AGENT:=claude}"
# The tools an agent has (Claude Code --tools): it reads code, runs the read-only
# commands AGENT_BASH allows, and writes its own output files. RUNNER-SETUP.md section 2e.
AGENT_TOOLS="Read,Grep,Glob,Edit,Write,Bash"
# The Bash commands an agent may run (Claude Code allow rules; dontAsk denies the rest):
# git's read subcommands, wc, `git apply --check`, and, live, GitHub's public API without
# a token (AGENT_GITHUB, K1: is another PR merged); a replay (ATOM_REVIEW_HEAD) asks
# GitHub nothing, since it answers as of today.
AGENT_BASH=("Bash(git log *)" "Bash(git show *)" "Bash(git blame *)" "Bash(git diff *)"
            "Bash(git grep *)" "Bash(git cat-file *)" "Bash(git ls-files *)"
            "Bash(git ls-tree *)" "Bash(git rev-parse *)" "Bash(git merge-base *)"
            "Bash(git apply --check *)" "Bash(wc *)")
AGENT_GITHUB="Bash(curl -s https://api.github.com/*)"

# A cancelled run or the job's timeout-minutes (INT, then TERM, to the step's pid, which
# is run_one.sh's): every background job and the agent it runs end with it.
_on_signal() {
  local j
  for j in $(jobs -p); do pkill -TERM -P "$j" 2>/dev/null || true; kill -TERM "$j" 2>/dev/null || true; done
  wait || true
  echo "run_one was stopped by a signal: the run was cancelled or reached its timeout-minutes" >&2
  _drop_worktrees; exit 143
}
# WORK is kept on failure for whoever is paged (run_one.sh removes it on success); what
# git can make again is dropped: the merge target's worktree (unregistered from $PROJ)
# and the head images (head_images). The text artifacts stay.
_drop_worktrees() {
  [ -n "${W:-}" ] || return 0
  if [ -d "$W/merge-target" ]; then
    git -C "$PROJ" worktree remove --force "$W/merge-target" 2>/dev/null || true
  fi
  git -C "$PROJ" worktree prune 2>/dev/null || true
  rm -rf "$W/head"
}
run_traps() {
  trap _drop_worktrees EXIT
  trap _on_signal TERM INT
}

# AGENT_ARGS, what every agent command carries after its entrypoint, the prompt after it
# (run_panel's finder and verifier): headless (-p) in dontAsk mode, so a
# call no rule allows is denied, never run; AGENT_TOOLS alone, MCP denied by name;
# read access to <own dir> and the <read tree>s besides its working directory
# (--add-dir); and the allow rules: Edit (which covers Write) under <own dir>, the one
# place it writes, AGENT_BASH, and the finder's own check (`_panel.py union`, the skill
# in AGENT_ROOT). The list options take the words that follow them up to the next
# option, so -p ends them.
agent_args() {  # <own dir> [<read tree>...]
  local allow=("Edit(/$1/**)" "${AGENT_BASH[@]}")
  if [ -z "${ATOM_REVIEW_HEAD:-}" ]; then allow+=("$AGENT_GITHUB"); fi
  allow+=("Bash(python3 ${AGENT_ROOT:-$PWD}/.claude/skills/review-pr/_panel.py union *)")
  AGENT_ARGS=(--tools "$AGENT_TOOLS" --disallowedTools 'mcp__*' --permission-mode dontAsk
              --add-dir "$@" --allowedTools "${allow[@]}" -p)
}

# <cmd...> as an agent runs: in AGENT_ROOT, within <seconds>, with no GitHub token in
# its environment (the agents read GitHub's public API alone). Its exit code; 124 when
# the time ran out. In the background and waited for, so a signal to run_one.sh is taken
# at once (_on_signal ends it).
agent_run() {  # <seconds> <log> <cmd...>
  local secs="$1" log="$2" rc=0; shift 2
  (cd "$AGENT_ROOT" && exec env -u GH_TOKEN -u GITHUB_TOKEN timeout "$secs" "$@") > "$log" 2>&1 &
  wait $! || rc=$?
  return "$rc"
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

# 1) fetch (the skill's own Step-1 fetcher) into the run's WORK dir, W, made here (and
# removed by run_one.sh when the review succeeds). What fetch.sh prints -- the PR's own
# text among it: comments, paths, conflicted file names -- goes to $W/fetch.out, and to
# the log only through log_untrusted.
fetch_work() {
  say "fetch..."
  W=$(mktemp -d "${TMPDIR:-/tmp}/review-pr-XXXXXX")
  # errexit must not win here: a failing fetch is classified below, never an exit with
  # no status.
  local rc=0
  (cd "$PROJ" && export REVIEW_WORK="$W" && bash "$SKILL/fetch.sh" "$PR" "$REPO") > "$W/fetch.out" 2>&1 || rc=$?
  log_untrusted "$W/fetch.out"
  [ "$rc" -eq 0 ] || fail 1 "fetch.sh failed (exit $rc); its output is above ($W/fetch.out)"
}

# A head already reviewed (scope.json `reviewed`, _scope.reviewed: the bot's newest
# review is on it) runs no agent: decided once, here, before any starts. _publish.py
# asks the same rule again before it posts. The run's end is recorded (_collect.py
# reviewed: reports/PR-<pr>/reviewed.json), so _publish.py tells it from a run that made
# no verdict. Exits 0: nothing failed, nothing is new.
reviewed_stop() {
  local seen
  seen=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["reviewed"] is True)' "$W/scope.json") \
    || fail 8 "scope.json does not say whether this head was already reviewed -- see $W/fetch.out"
  if [ "$seen" = True ]; then
    python3 "$SKILL/_collect.py" reviewed "$W" \
      || fail 8 "this head is already reviewed, and that could not be recorded for _publish.py -- see the line above"
    say "this head is already reviewed: ${ATOM_BOT_LOGIN:-the bot}'s newest review is on it; no agent runs and nothing is posted"
    _drop_worktrees; rm -rf "$W"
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
    || fail 1 "a replay (ATOM_REVIEW_HEAD) has no repository of its own at $W/repo, so its agents would work in the checkout; nothing ran"
  AGENT_ROOT="$W/repo"
}

# One agent: up to ATOM_REVIEW_RETRIES (default 2) attempts of ATOM_AGENT_TIMEOUT each,
# none started past the run's DEADLINE; a timeout is not retried. It succeeds when the
# agent exited 0 and left a non-empty <out-file>. What attempt n printed goes to
# <log dir>/<n>.log, never to the job log (a line there could be a workflow command).
run_agent() {  # <label> <prompt-file> <out-file> <log dir> <cmd...>
  local label="$1" pf="$2" out="$3" st="$4"; shift 4
  local n=0 max="${ATOM_REVIEW_RETRIES:-2}" rc
  mkdir -p "$st"
  while :; do
    if [ $(( $(date +%s) + ATOM_AGENT_TIMEOUT )) -gt "$DEADLINE" ]; then
      say "$label: not enough of ATOM_RUN_BUDGET=${ATOM_RUN_BUDGET}s left to start an attempt"; return 1
    fi
    n=$((n + 1)); rm -f "$out"
    rc=0; agent_run "$ATOM_AGENT_TIMEOUT" "$st/$n.log" "$@" "$(cat "$pf")" || rc=$?
    if [ "$rc" -eq 0 ] && [ -s "$out" ]; then return 0; fi
    if [ "$rc" -eq 124 ]; then
      say "$label: timed out after ATOM_AGENT_TIMEOUT=${ATOM_AGENT_TIMEOUT}s ($st/$n.log)"; return 1
    fi
    if [ "$n" -ge "$max" ]; then
      say "$label failed after $max attempts (exit $rc; $st/$n.log)"; return 1
    fi
    say "$label attempt $n failed (exit $rc); retrying in $((n * 10))s"; sleep $((n * 10))
  done
}

# The directories of WORK an agent reads and never writes: the head's files, the merge
# target and the CI evidence (fetch.sh), each linked into its directory.
READ_TREES=(head merge-target ci)

# 2) the panel (SKILL.md Step 7.7): one finder follows all of SKILL.md in its own
# directory and writes card.json, steps.json and findings.jsonl; `_panel.py union` checks
# them. One verifier (ATOM_REVIEW_REFUTER_AGENT, else the finder's agent) gets its own
# seat (_panel.py seat) and writes ballot.jsonl there; the gate posts what it SURVIVED.
run_panel() {
  local d="$W/finder-1" t
  LOGS="$W/.agents"; mkdir -p "$LOGS"
  TREES=()
  for t in "${READ_TREES[@]}"; do if [ -d "$W/$t" ]; then TREES+=("$W/$t"); fi; done
  say "finder..."
  mkdir -p "$d"
  find "$W" -maxdepth 1 -type f -exec cp {} "$d/" \;
  for t in "${READ_TREES[@]}"; do if [ -d "$W/$t" ]; then ln -sfn "$W/$t" "$d/$t"; fi; done
  # steps.json with every key and entry union asks for, empty (_panel.skeleton).
  python3 "$SKILL/_panel.py" skeleton "$W" "$d" \
    || fail 8 "could not write the finder's steps.json skeleton (the line above says why)"
  REVIEW_PROJ="$AGENT_ROOT" bash "$SKILL/render.sh" worker "$d" > "$LOGS/finder-1.prompt"
  agent_args "$d" ${TREES[@]+"${TREES[@]}"}
  run_agent finder "$LOGS/finder-1.prompt" "$d/card.json" "$LOGS/finder-1" "$AGENT" "${AGENT_ARGS[@]}" \
    || fail 6 "the finder did not finish (its last lines are above; what it printed is in $LOGS/finder-1/); nothing is posted"
  # What union says quotes what the finder wrote: to the log through log_untrusted.
  rc=0; python3 "$SKILL/_panel.py" union "$W" "" "$d" > "$W/union.out" 2>&1 || rc=$?
  log_untrusted "$W/union.out"
  [ "$rc" -eq 0 ] \
    || fail 8 "union refused the finder's files (the lines above say why) -- see $W/panel.json and $d/"

  SEAT_NAMES=()
  if [ -s "$W/union.jsonl" ]; then
    local name s
    name="v1-$(basename "$REFUTER_BIN")"
    say "verifier..."
    s=$(python3 "$SKILL/_panel.py" seat "$W" "$name") || fail 8 "could not make the verifier's seat"
    VOTER="$name" REVIEW_PROJ="$AGENT_ROOT" bash "$SKILL/render.sh" refuter "$s" > "$LOGS/$name.prompt"
    agent_args "$s" ${TREES[@]+"${TREES[@]}"}
    run_agent verifier "$LOGS/$name.prompt" "$s/ballot.jsonl" "$LOGS/$name" "$REFUTER_BIN" "${AGENT_ARGS[@]}" \
      || fail 6 "the verifier did not finish (its last lines are above; what it printed is in $LOGS/$name/); nothing is posted"
    SEAT_NAMES=("$name")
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
    fail 7 "the review was withheld by the gate; why is its output just above (gates.out); re-comment to retry"
  fi
  say "collect..."
  python3 "$SKILL/_collect.py" "$W"
}
