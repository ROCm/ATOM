#!/usr/bin/env bash
# Headless review of one PR: fetch -> finders -> verifiers -> gates -> collect.
# Lives in the review-pr skill dir and drives the rest of the skill (calls its fetch.sh and
# triage.py). The agents are the runner's configured entrypoints (ATOM_REVIEW_AGENT,
# ATOM_REVIEW_REFUTER_AGENT; RUNNER-SETUP.md section 2). Publishing is a separate step
# (_publish.py); this script does not publish.
#
# This is the backend of the atom-bot review workflow, and can also be run by hand.
#
# The verifier is ATOM_REVIEW_REFUTER_AGENT (another model family, when the runner has one),
# else the finder's own agent.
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
say() { echo "[run_one #$PR] $*"; }
# A failed review: an ::error annotation with the reason, and a non-zero exit (the workflow
# then comments on the PR with the run's URL).
fail() {  # <exit-code> <message...>
  local code="$1"; shift
  echo "::error title=review-pr::$*"
  exit "$code"
}
run_traps

# The run's deadline, inside the job's timeout-minutes, anchored at the start: the fetch,
# the prompt check and the ping spend the same wall clock the agents do.
DEADLINE=$(( $(date +%s) + ATOM_RUN_BUDGET ))

# The model may not be in Claude's model catalog; disable the unknown-model window enforcement.
export CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT=1 PYTHONUTF8=1

# The runner's Claude entrypoint: ATOM_REVIEW_AGENT, whose default _run_lib.sh sets
# (`claude` on PATH), talking to the endpoint ANTHROPIC_BASE_URL names when it is set,
# else Claude Code's default. A runner whose agent needs a wrapper names it in its .env.
AGENT="$ATOM_REVIEW_AGENT"
# The verifier's entrypoint, a single executable (AGENT_ARGS are appended to it).
REFUTER_BIN="${ATOM_REVIEW_REFUTER_AGENT:-$AGENT}"

fetch_work
say "WORK=$W"
# Already reviewed (the bot's newest review is on this head): no agent runs.
reviewed_stop
# Where the agents run (agent_root: a replay's own repository, else this checkout); they
# are told it is the project root.
agent_root

run_panel

gate_and_collect

# Drop what git can make again (_drop_worktrees: the merge target's worktree, registered
# in $PROJ, and the head images), then WORK itself: the review is in reports/. On a
# failure WORK is kept for whoever is paged.
_drop_worktrees
rm -rf "$W"

say "done. report in $SKILL/reports/PR-$PR/ (uncommitted, unpublished)"
