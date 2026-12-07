#!/usr/bin/env bash
# Headless review of one PR: fetch -> finders -> verifiers -> gates -> collect.
# Lives in the review-pr skill dir and drives the rest of the skill (calls its fetch.sh and
# triage.py). The agents are the runner's configured entrypoints (ATOM_REVIEW_AGENT,
# ATOM_REVIEW_REFUTER_AGENT; RUNNER-SETUP.md section 2). Publishing is a separate step
# (_publish.py); this script does not publish.
#
# This is the backend of the atom-bot review workflow, and can also be run by hand.
#
# ⚠️ Must run in a plain terminal / the runner, NOT inside an auto-mode Claude session — the
#    auto-mode classifier blocks a headless sub-agent launched with
#    --dangerously-skip-permissions as "Create Unsafe Agents". A runner is a plain shell.
#
# ⚠️ Cross-family strength: one verifier seat (the default) is the refuter alone --
#    ATOM_REVIEW_REFUTER_AGENT, else the worker's own family. With more seats they alternate
#    between a second family and the worker's, so a panel is mixed whenever one exists.
set -euo pipefail

# Cheapest precondition first, and the only one that needs no environment: this runs
# BEFORE the repo is located, so a misconfigured pair is refused in a directory where
# run_one could not start at all. Below, `git rev-parse` would fail first and report
# 128, which says nothing about the knobs.
. "$(dirname "${BASH_SOURCE[0]}")/_run_lib.sh"   # the two defaults, and every part below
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
say() { echo "[run_one #$PR] $*"; }
# Classify a failed review and expose it so the notify step @-mentions the RIGHT owner:
#   model -> the model backend | flow -> this review pipeline | env -> runner box.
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

# The workflow's timeout-minutes is the real ceiling: AGENT_TIMEOUT x RETRIES x (worker+refuter)
# can exceed it, and a run killed at the job cap dies mid-agent with no classified status. Cap the
# retries against a deadline that sits inside it instead. Anchored here, at the start: the fetch,
# the prompt check and the agents' one-word ping all spend the same wall clock the agents do, and a budget
# that starts counting after them can still overrun the job cap.
# Both defaults are set at the top of this file, before the budget precondition that
# needs them. Declaring them twice would mean changing one and silently keeping the other.
DEADLINE=$(( $(date +%s) + ATOM_RUN_BUDGET ))

# The model may not be in Claude's model catalog; disable the unknown-model window enforcement.
# The container runs as root; declare the docker sandbox so headless tools work.
export CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT=1 IS_SANDBOX=1 PYTHONUTF8=1

# gh's own login may be broken (GraphQL 401 observed) while ~/.git-credentials is fine. If so,
# hold the token in a PLAIN var and hand it only to fetch.sh and the questions about its
# quota (_run_lib.sh with_fetch_token) -- never `export` it, or the headless review agent (--dangerously-skip-permissions on untrusted PR content) inherits a
# GitHub token from its environment. RUNNER-SETUP.md's GH_CONFIG_DIR path avoids needing this.
# The token is the one git itself gives from that store (`git credential fill`,
# _identity.credential); where git gives none, why goes to the log and gh goes on alone.
GH_FALLBACK_TOK=""
if ! gh api repos/"$REPO" --jq .full_name >/dev/null 2>&1; then
  GH_FALLBACK_TOK=$(python3 "$SKILL/_identity.py" credential ~/.git-credentials) || GH_FALLBACK_TOK=""
fi

# The runner's Claude entrypoint: ATOM_REVIEW_AGENT, whose default _run_lib.sh sets
# (`claude` on PATH), talking to the endpoint ANTHROPIC_BASE_URL names when it is set,
# else Claude Code's default -- the one model exit the agents' sandbox gives them. A
# runner whose agent needs a wrapper names it in its .env.
AGENT="$ATOM_REVIEW_AGENT"
# Cross-family (restores the verifiers' value): point ATOM_REVIEW_REFUTER_AGENT at an
# entrypoint of a DIFFERENT model family. It must be a single executable: the panel
# appends AGENT_ARGS (_run_lib.sh) after it, so a value carrying its own flags
# (`<cmd> --backend <family>`) is not runnable here: such a command is a one-line wrapper
# script the runner supplies and names in that variable (RUNNER-SETUP.md section 2).
# One verifier seat (ATOM_REVIEW_VERIFIERS=1, the default) is REFUTER_BIN, which stays
# same-family unless ATOM_REVIEW_REFUTER_AGENT is set -- decided 2026-11-09 on the
# evidence then: cross-family ran end to end (a refuter of another model family vs the worker, ATOM#3034) and
# killed 0 of 6, and the same-family refuter killed 6 of 254 over 64 runs, so one run
# could not separate them. With more seats the panel alternates a second family (that
# variable, else none) with the worker's own. agents.txt records which entrypoint sat
# in each seat, decided here in the shell so no agent reports on itself.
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
