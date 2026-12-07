#!/usr/bin/env bash
# Headless review of one PR: fetch -> finders -> verifiers -> gates -> collect.
# Lives in the review-pr skill dir and drives the rest of the skill (calls its fetch.sh and
# triage.py). The agents are the runner's configured entrypoints (ATOM_REVIEW_AGENT,
# ATOM_REVIEW_REFUTER_AGENT; RUNNER-SETUP.md section 2). Publishing is a separate step
# (_publish.py); this script does not publish.
#
# This is the backend of the atom-bot review workflow, and can also be run by hand.
#
# ⚠️ Cross-family strength: one verifier seat (the default) is the refuter alone --
#    ATOM_REVIEW_REFUTER_AGENT, else the worker's own family. With more seats they alternate
#    between a second family and the worker's, so a panel is mixed whenever one exists.
set -euo pipefail

. "$(dirname "${BASH_SOURCE[0]}")/_run_lib.sh"   # the two defaults, and every part below
# First, before the repo is located: two phases (finders, then verifiers) run in series and
# a phase that cannot fit the budget is refused, so the budget must hold two agent timeouts.
if [ $(( ATOM_AGENT_TIMEOUT * 2 )) -gt "$ATOM_RUN_BUDGET" ]; then
  echo "::error title=review-pr::ATOM_AGENT_TIMEOUT=${ATOM_AGENT_TIMEOUT}s x2 phases (finders + verifiers) exceeds ATOM_RUN_BUDGET=${ATOM_RUN_BUDGET}s, so the verifiers could not start and the review would be withheld after the finders had already run. Raise ATOM_RUN_BUDGET to at least $(( ATOM_AGENT_TIMEOUT * 2 ))s, or lower ATOM_AGENT_TIMEOUT." >&2
  exit 2
fi

PR="${1:?usage: run_one.sh <pr> [owner/repo]}"
REPO="${2:-ROCm/ATOM}"
SKILL="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # .claude/skills/review-pr
PROJ="$(git -C "$SKILL" rev-parse --show-toplevel)"     # repo root
STATUS="${GITHUB_WORKSPACE:-$PROJ}/.atom-review-status"
say() { echo "[run_one #$PR] $*"; }
# Classify a failed review so the notify step @-mentions its owner (_notify.py OWNERS):
#   model -> the model backend | flow -> this review pipeline | env -> runner box.
# Writes <class>TAB<message> to the status file the workflow reads, plus an ::error annotation.
fail() {  # <class> <exit-code> <message...>
  local cls="$1" code="$2"; shift 2
  say "$*"
  echo "::error title=${ATOM_BOT_LOGIN:-aiter-bot}::[$cls] $*"
  printf '%s\t%s\n' "$cls" "$*" > "$STATUS"
  exit "$code"
}
rm -f "$STATUS"   # fresh run: never inherit a previous run's verdict
# A status for every unclassified end, however it ends (_run_lib.sh run_traps) -- set
# before the run starts, so a run that cannot start says so too.
run_traps
if [ -z "${REVIEW_PR_RUN:-}" ]; then
  # A run's every unit is the user manager's (_run.sh): probed with what starts one, a
  # scope of it. Where none starts, no run does.
  systemd-run --user --scope --quiet --collect -- true >/dev/null 2>&1 \
    || fail env 9 "systemd-run --user --scope starts no unit for this user (XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-unset}); a review runs as units of its user manager -- see RUNNER-SETUP.md"
  # A run SIGKILLed before this one ended nothing: its slice is stopped here.
  sandbox_sweep
  # This script is a run (_run.sh): it, its jobs and its agents' scopes are units of one
  # slice, all stopped when it ends however it ends. _run.sh is this script's child, in
  # the background so a TERM or INT sent here (the workflow step's pid is this script's:
  # `exec bash run_one.sh`) is taken now, and passed on to it (_on_signal, RUN_PID),
  # whose holder stops the slice. A signal before $! is recorded is held (signalled)
  # and taken once it is, so the run it started is passed it, never left running.
  signalled=""
  trap 'signalled=1; [ -z "${RUN_PID:-}" ] || _on_signal' TERM INT
  bash "$SKILL/_run.sh" bash "$SKILL/run_one.sh" "$@" <&0 &
  RUN_PID=$!
  [ -z "$signalled" ] || _on_signal
  rc=0; wait "$RUN_PID" || rc=$?
  # _run.sh's 9 with no status from the run is a run that never started (the probe
  # above passed, the start did not): the runner's. A run that started and ended
  # without a status (its holder SIGKILLed) is left to _on_exit.
  [ "$rc" -ne 9 ] || [ -f "$STATUS" ] \
    || fail env 9 "the run did not start (systemd-run --user --scope failed after the probe passed); nothing ran -- see the line above and RUNNER-SETUP.md"
  exit "$rc"
fi

# The run's deadline, inside the job's timeout-minutes, anchored at the start: the fetch,
# the prompt check and the ping spend the same wall clock the agents do.
DEADLINE=$(( $(date +%s) + ATOM_RUN_BUDGET ))

# The model may not be in Claude's model catalog; disable the unknown-model window enforcement.
export CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT=1 PYTHONUTF8=1

# gh's own login may be broken while ~/.git-credentials is fine: then the token git gives
# from that store (_identity.credential) is held in a PLAIN var, never exported, and handed
# only to fetch.sh and its quota questions (_run_lib.sh with_fetch_token).
GH_FALLBACK_TOK=""
if ! gh api repos/"$REPO" --jq .full_name >/dev/null 2>&1; then
  GH_FALLBACK_TOK=$(python3 "$SKILL/_identity.py" credential ~/.git-credentials) || GH_FALLBACK_TOK=""
fi

# The runner's Claude entrypoint: ATOM_REVIEW_AGENT, whose default _run_lib.sh sets
# (`claude` on PATH), talking to the endpoint ANTHROPIC_BASE_URL names when it is set,
# else Claude Code's default. A runner whose agent needs a wrapper names it in its .env.
AGENT="$ATOM_REVIEW_AGENT"
# Cross-family: ATOM_REVIEW_REFUTER_AGENT names an entrypoint of another model family, a
# single executable (AGENT_ARGS are appended to it; RUNNER-SETUP.md section 2). One seat
# (the default) is REFUTER_BIN, the worker's own unless that is set.
REFUTER_BIN="${ATOM_REVIEW_REFUTER_AGENT:-$AGENT}"

prompt_gate

# The agents' credential is a variable of the runner's .env (_sandbox.sh
# AGENT_CREDENTIALS): none set, no agent can authenticate, and nothing runs. Whether the
# model answers is asked of the agent itself, in its sandbox, before the panel
# (run_panel, agent_ping).
_cred_err=$(agent_credential 2>&1) || fail env 5 "$_cred_err"

fetch_work
say "WORK=$W"
# Already reviewed (the bot's newest review is on this head): no agent runs.
reviewed_stop
# Where the agents run (agent_root: a replay's own repository, else this checkout); they
# are told it is the project root.
agent_root

run_panel

# Who ran each seat, decided in the shell where no agent reports on itself. The card's
# Panel line (written by _panel.py) carries the same, with each verifier's name.
_other=""
for _v in ${VERIFIERS[@]+"${VERIFIERS[@]}"}; do [ "$_v" = "$AGENT" ] || _other=1; done
{ printf 'finders:   %s x %s\n' "$AGENT" "$NF"
  printf 'verifiers: %s\n' "${VERIFIERS[*]:-none (no finding to vote on)}"
  if [ "${#VERIFIERS[@]}" -eq 0 ]; then
    printf 'cross-family: n/a -- no verifier ran\n'
  elif [ -n "$_other" ]; then
    printf 'cross-family: YES\n'
  else
    printf 'cross-family: NO -- every verifier is the finders own entrypoint; point\n'
    printf '  ATOM_REVIEW_REFUTER_AGENT at a different model to restore it.\n'
  fi
} > "$W/agents.txt"

gate_and_collect

# Drop what git can make again (_drop_worktrees: the merge target's worktree, registered
# in $PROJ, and the head images). WORK itself is the run's directory, _run.sh's to remove
# once the run is over: on success, whole; on a failure kept for debug.
_drop_worktrees

say "done. report in $SKILL/reports/PR-$PR/ (uncommitted, unpublished)"
