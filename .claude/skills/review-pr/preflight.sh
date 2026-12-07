#!/usr/bin/env bash
# Runner preflight self-check: run once after the runner is installed to confirm the
# environment a PR review needs is present. All green = atom-bot review runs end to end
# on trigger. Fix any red per its hint. Read-only, changes nothing.
#   bash .claude/skills/review-pr/preflight.sh
#   bash .claude/skills/review-pr/preflight.sh --runtime   # the [runtime] checks alone
#   bash .claude/skills/review-pr/preflight.sh --model     # the agent and its credential
# Run it as the same user the runner runs as, with the runner's .env loaded.
set -uo pipefail
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # the review-pr skill dir
ok=0; bad=0
chk() { if eval "$2" >/dev/null 2>&1; then echo "  ✅ $1"; ok=$((ok+1)); else echo "  ❌ $1 — $3"; bad=$((bad+1)); fi; }
# The tools a run calls, each run as a run calls it, not read from --help. The selftest
# workflow runs these alone on its runner (--runtime).
runtime_checks() {
  chk "python3 available" "command -v python3" "install python3"
  chk "git available" "command -v git" "install git"
  chk "git merges two commits without a worktree (merge-tree --write-tree, git 2.38+)" \
      "git -C '$S' merge-tree --write-tree HEAD HEAD" \
      "fetch.sh decides whether a PR still merges into its base with git merge-tree --write-tree: install git 2.38 or later"
  # Every attribute-sensitive git call (_scope.git_at, _fetch_lib.sh git_attr) passes it.
  chk "git reads attributes from a commit (--attr-source, git 2.41+)" \
      "git -C '$S' --attr-source=HEAD diff --numstat HEAD HEAD" \
      "_scope.py and fetch.sh read .gitattributes from the merge base (git --attr-source): install git 2.41 or later (RUNNER-SETUP.md)"
  chk "curl available" "command -v curl" "install curl"
  chk "gh available" "command -v gh" "install GitHub CLI (gh) — fetch.sh Step 1 calls it"
  chk "gh knows baseRefOid (recent enough)" "gh pr view --help 2>&1 | grep -q baseRefOid" "gh too old: 'gh pr view --json ...,baseRefOid' fails and fetch.sh aborts at Step 1 (seen on gh 2.23.0). Install a current gh (>= 2.24)."
  chk "gh pages into one JSON array (api --paginate --slurp)" \
      "gh api --paginate --slurp rate_limit" \
      "fetch.sh reads the PR's reviews with gh api graphql --paginate --slurp: install a gh that has --slurp (RUNNER-SETUP.md)"
}
# One mode: the agent ATOM_REVIEW_AGENT names (default `claude`, _run_lib.sh) talks to the
# model endpoint ANTHROPIC_BASE_URL names when the runner sets it, else Claude Code's
# default (RUNNER-SETUP.md section 2). Whether the model answers is the agent's own
# one-word answer, run as a review runs it (agent_ping).
model_checks() {
  local _d _a
  _d=$(mktemp -d); AGENT_ROOT=$(git -C "$S" rev-parse --show-toplevel); agent_args "$_d"
  for _a in "$ATOM_REVIEW_AGENT" ${ATOM_REVIEW_REFUTER_AGENT:+"$ATOM_REVIEW_REFUTER_AGENT"}; do
    chk "agent runnable ($_a)" "command -v '$_a'" "$_a is not executable / not on PATH: set ATOM_REVIEW_AGENT in the runner's .env (RUNNER-SETUP.md section 2)"
    chk "agent answers a one-word prompt, run as a review runs it ($_a)" \
        'agent_ping "$_a" "$_d/ping.log"; [ "$PING_CLASS" = ok ]' \
        "$_a gave no answer: the model endpoint (${ANTHROPIC_BASE_URL:-api.anthropic.com, the Claude Code default}) is down, refused the agent's credential, or does not serve its model; what it printed is in $_d/ping.log"
  done
  if [ "$bad" -eq 0 ]; then rm -rf "$_d"; fi
}
# The machine variables a review needs from the runner's .env (RUNNER-SETUP.md section
# 2): the one list of them. check_prompts.py checks each .env block there names each.
MACHINE_VARS="TMPDIR GH_CONFIG_DIR PATH"
if [ "${1:-}" = --machine-vars ]; then
  echo "$MACHINE_VARS"; exit 0
fi
if [ "${1:-}" = --runtime ]; then
  runtime_checks
  [ "$bad" -eq 0 ]; exit
fi
if [ "${1:-}" = --model ]; then
  . "$S/_run_lib.sh"
  model_checks
  [ "$bad" -eq 0 ]; exit
fi
. "$S/_run_lib.sh"   # preflight_prompts, agent_args, agent_ping

echo "=== atom-review-bot runner preflight (user=$(whoami)) ==="

echo "[skill scripts present]"
for s in fetch.sh _fetch_lib.sh _ci.py triage.py _scope.py render.sh run_one.sh _run_lib.sh _collect.py _publish.py _notify.py _panel.py _atom_triage.py _asof.py; do
  chk "$s present" "[ -f '$S/$s' ]" "missing $S/$s"
done

echo "[check_prompts]"
# Drift is two of check_prompts' checks; naming them all "drift" sends the reader to
# regenerate files that were never the problem. Print what it said.
preflight_prompts "$S"

echo "[tooling guards]"
st=$(bash "$S/selftest.sh" 2>&1); st_rc=$?
if [ "$st_rc" -eq 0 ]; then
  echo "  ✅ guards hold (selftest.sh)"; ok=$((ok+1))
else
  # A check that did not run is not a check that passed: all selftest said, as it said it.
  echo "  ❌ selftest.sh failed (exit $st_rc); what it said:"; printf '%s\n' "$st"; bad=$((bad+1))
fi

echo "[runner .env]"
for _v in $MACHINE_VARS; do
  chk "$_v set" "[ -n \"\${$_v:-}\" ]" "set $_v in the runner's .env (RUNNER-SETUP.md section 2)"
done

echo "[runtime]"
runtime_checks

echo "[headless agent + model endpoint]"
model_checks

echo "[persistence]"
# Match the runner registered for THIS repo. A box registered for several repos lists several
# units, and checking whichever sorts first can report green for someone else's runner -- or red
# for a correctly installed one. Fall back to the user scope, where svc.sh puts it without sudo.
# Each value is systemctl's own (`show --property ... --value`), never a column cut from
# a listing: the Id of each loaded unit the pattern names, then the first one's Restart.
runner_unit() {  # [--user]: the Id of the first loaded unit actions.runner.*ATOM* names
  local u
  while IFS= read -r u; do
    if [ -n "$u" ]; then echo "$u"; return; fi
  done < <(systemctl "$@" show --property=Id --value 'actions.runner.*ATOM*' 2>/dev/null)
}
scope=""
svc=$(runner_unit)
if [ -z "$svc" ]; then
  svc=$(runner_unit --user)
  [ -n "$svc" ] && scope="--user"
fi
[ -n "$svc" ] && echo "     unit: $svc${scope:+ (user scope)}"
chk "runner is a systemd service (survives reboot and crash)" \
    "[ -n \"$svc\" ] && systemctl $scope is-enabled \"$svc\" >/dev/null 2>&1 && [ \"\$(systemctl $scope show --property=Restart --value \"$svc\" 2>/dev/null)\" = always ]" \
    "a hand-started runner dies on the next reboot; the job then sits in 'queued' with no failure and no notification -- install it (sudo ./svc.sh install <user>) and add the Restart=always drop-in (RUNNER-SETUP.md section 5)"

echo "[publish identity]"
# _publish.py's own token and its own question to GitHub: the token is read from the
# credential store as _publish.py reads it, and never put on a command line.
if [ -n "${ATOM_BOT_TOKEN:-}${ATOM_BOT_TOKEN_FILE:-}" ]; then
  who="$(cd "$S" && python3 -c 'import _publish; print(((_publish._user() or {}).get("login") or "") if _publish.TOK else "")' 2>/dev/null)"
  chk "bot token valid (identity=${who:-?})" "[ -n '$who' ]" "ATOM_BOT_TOKEN(_FILE) invalid"
  # PYTHONPATH, because RUNNER-SETUP section 6 documents running this from the repo root,
  # where the import fails and `want` silently degrades to the default -- firing the
  # identity-mismatch warning for every correctly-configured bot that is not that default,
  # which teaches operators to ignore the one warning that matters.
  want=$(PYTHONPATH="$S" ATOM_BOT_LOGIN="${ATOM_BOT_LOGIN:-}" \
    python3 -c "import _identity;print(_identity.login())" 2>/dev/null || echo aiter-bot)
  [ "$who" = "$want" ] || echo "     ⚠ identity is '$who', not '$want' — comments would post as $who (set ATOM_BOT_LOGIN to match the token's owner)"
else
  echo "  ⚠ ATOM_BOT_TOKEN / ATOM_BOT_TOKEN_FILE not set — the workflow injects it from a secret; export one to verify locally"
fi

echo "=== $ok green / $bad red ==="
[ "$bad" -eq 0 ] && echo "runner ready: atom-bot review can run end to end." || echo "fix the red items before triggering."
exit "$bad"
