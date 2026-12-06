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
DEADLINE=$(( $(date +%s) + ATOM_RUN_BUDGET ))

# GLM-5.3 is not in Claude's model catalog; disable the unknown-model window enforcement.
# The container runs as root; declare the docker sandbox so headless tools work.
export CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT=1 CLAUDE_GLM_QUIET=1 IS_SANDBOX=1 PYTHONUTF8=1

# gh's own login may be broken (GraphQL 401 observed) while ~/.git-credentials is fine. If so,
# hold the token in a PLAIN var and hand it only to fetch.sh's env below -- never `export` it, or
# the headless review agent (--dangerously-skip-permissions on untrusted PR content) inherits a
# GitHub token from its environment. RUNNER-SETUP.md's GH_CONFIG_DIR path avoids needing this.
# The file is read as what it is, a git credential store: each line a URL, the token its
# password (_identity.credential).
GH_FALLBACK_TOK=""
if ! gh api repos/"$REPO" --jq .full_name >/dev/null 2>&1; then
  GH_FALLBACK_TOK=$(python3 "$SKILL/_identity.py" credential ~/.git-credentials || true)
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

prompt_gate

glm_probe

fetch_work

applies_recheck
say "WORK=$W"
# Where the agents run. A replay (ATOM_REVIEW_HEAD) gets its own repository from fetch.sh,
# $W/repo: only the objects of the replayed head, the base tip of that time and the heads
# its kept reviews read, no remote, no FETCH_HEAD, this skill and REVIEW.md copied in. The agents run there
# and are told it is the project root, so nothing in the checkout this runs from -- later
# branches, today's main, the skill's eval cases -- is in their repository.
AGENT_ROOT="$PROJ"
if [ -d "$W/repo/.git" ]; then AGENT_ROOT="$W/repo"; fi

run_panel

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

gate_and_collect

# Clean up the scratch WORK dir + its worktrees on success (set -e keeps it on failure for debug).
for wt in "$W/merge-target" "$W/head"; do [ -d "$wt" ] && git -C "$PROJ" worktree remove --force "$wt" 2>/dev/null || true; done
rm -rf "$W"
git -C "$PROJ" worktree prune 2>/dev/null || true

say "done. report in $SKILL/reports/PR-$PR/ (uncommitted, unpublished)"
