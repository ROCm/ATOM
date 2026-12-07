#!/usr/bin/env bash
# Runner preflight self-check: run once after the runner is installed to confirm the
# environment a PR review needs is present. All green = atom-bot review runs end to end
# on trigger. Fix any red per its hint. Read-only, changes nothing.
#   bash .claude/skills/review-pr/preflight.sh
#   bash .claude/skills/review-pr/preflight.sh --runtime   # the [runtime] checks alone
#   bash .claude/skills/review-pr/preflight.sh --model     # the agent, its credential, its exits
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
# model endpoint, which with api.github.com is all its sandbox reaches: the endpoint
# ANTHROPIC_BASE_URL names when the runner sets it, else Claude Code's default,
# api.anthropic.com (RUNNER-SETUP.md section 2), with the credential variable the runner
# sets (AGENT_CREDENTIALS). Whether the model answers is the agent's own one-word answer
# in its sandbox, below ([agent sandbox], agent_ping); the exits line leaves a live
# review's exits in SBX_EXITS for those lines.
model_checks() {
  chk "ATOM_REVIEW_AGENT runnable ($ATOM_REVIEW_AGENT)" "[ -x '$ATOM_REVIEW_AGENT' ] || command -v '$ATOM_REVIEW_AGENT'" "ATOM_REVIEW_AGENT is not executable / not on PATH: set it in the runner's .env (RUNNER-SETUP.md section 2)"
  chk "an agent credential is set (one of $AGENT_CREDENTIALS)" 'agent_credential' \
      "set one of $AGENT_CREDENTIALS in the runner's .env (claude setup-token gives CLAUDE_CODE_OAUTH_TOKEN); a login under ~/.claude is not seen in the sandbox (RUNNER-SETUP.md section 2)"
  chk "the agents' exits: the model endpoint (${ANTHROPIC_BASE_URL:-api.anthropic.com:443, the Claude Code default}) and api.github.com:443" \
      'sandbox_exits live' \
      "ANTHROPIC_BASE_URL must be an http(s) URL naming a host name or a loopback address: the sandbox points that name at its own relay, which a bare non-loopback address cannot be (RUNNER-SETUP.md 'Agent sandbox')"
}
# The machine variables a review needs from the runner's .env (RUNNER-SETUP.md section
# 2): the one list of them. check_prompts.py checks each .env block there names each.
MACHINE_VARS="TMPDIR GH_CONFIG_DIR XDG_RUNTIME_DIR PATH"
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
# The sandbox it opens below is in a run's slice, as a review's are: so this runs as a
# run (_run.sh) wherever one starts (a scope of the user manager). Where none does, the sandbox lines are
# red, as they must be, and say why.
if [ -z "${REVIEW_PR_RUN:-}" ] && systemd-run --user --scope --quiet --collect -- true >/dev/null 2>&1; then
  exec bash "$S/_run.sh" bash "$S/preflight.sh" "$@"
fi
. "$S/_run_lib.sh"   # preflight_prompts, and the sandbox _sandbox.sh builds

echo "=== atom-review-bot runner preflight (user=$(whoami)) ==="

echo "[skill scripts present]"
for s in fetch.sh _fetch_lib.sh _ci.py triage.py _scope.py render.sh run_one.sh _run.sh _run_lib.sh _collect.py _publish.py _notify.py _panel.py _atom_triage.py _asof.py _sandbox.sh _sandbox_run.py _sandbox_net.py; do
  chk "$s present" "[ -f '$S/$s' ]" "missing $S/$s"
done

echo "[check_prompts]"
# Drift is two of check_prompts' checks; naming them all "drift" sends the reader to
# regenerate files that were never the problem. Print what it said.
preflight_prompts "$S"

echo "[tooling guards]"
# Its sandbox suites run real bounded sandboxes: a runner that cannot open one is red here.
st=$(bash "$S/selftest.sh" 2>&1); st_rc=$?
if [ "$st_rc" -eq 0 ]; then
  echo "  ✅ guards hold (selftest.sh, the sandbox's bounds included)"; ok=$((ok+1))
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

echo "[agent sandbox]"
# run_one.sh refuses to start an agent outside its sandbox (_sandbox.sh), and refuses a
# sandbox its cgroup does not bound (_sandbox_run.py), so a box that fails any line here
# runs no review at all (RUNNER-SETUP.md 'Agent sandbox'). After bwrap, the lines the
# bound needs -- cgroup v2, a user manager, linger -- each checked the way RUNNER-SETUP.md
# says to check it by hand; then one is built with the exits model_checks left in
# SBX_EXITS, as run_one does -- which is where memory and pids delegated to the
# user manager is shown, by _sandbox_run.py reading its own scope's limits back -- and
# each configured agent started inside it: an agent installed or configured outside the
# system directories needs ATOM_SANDBOX_RO. selftest.sh above showed each bound enforced.
_uid=$(id -u)
chk "bwrap available ($(bwrap --version 2>/dev/null || echo none))" "command -v bwrap" \
    "install bubblewrap (>= 0.4): every finder and verifier runs in its own bwrap sandbox"
chk "cgroup v2 unified hierarchy (stat -fc %T /sys/fs/cgroup: $(stat -fc %T /sys/fs/cgroup 2>/dev/null))" \
    '[ "$(stat -fc %T /sys/fs/cgroup)" = cgroup2fs ]' \
    "this host mounts cgroup v1, where no unprivileged sandbox can be bounded: boot the host with systemd.unified_cgroup_hierarchy=1"
chk "a systemd user manager answers (253 or later)" \
    "systemctl --user show-environment" \
    "no user manager for $(id -un): enable linger (below), and give the runner XDG_RUNTIME_DIR=/run/user/$_uid in its .env"
chk "linger is on for $(id -un) (/var/lib/systemd/linger/$(id -un))" \
    "[ -e '/var/lib/systemd/linger/$(id -un)' ]" \
    "sudo loginctl enable-linger $(id -un): the runner runs outside any login session, and only linger keeps its user manager up"
# A run SIGKILLed (the job's hard cap) ended nothing: its slice is stopped here, as at
# the start of the next run (sandbox_sweep).
sandbox_sweep
_sbx_dir=$(mktemp -d)
if sandbox_env; then
  # A live review's exits (model_checks, SBX_EXITS): the sandbox below binds their relays.
  sandbox_argv "$_sbx_dir" "$(git -C "$S" rev-parse --show-toplevel)" "$ATOM_MODEL_PROBE_TIMEOUT"
  chk "a bounded sandbox opens (its cgroup scope, with memory and pids delegated; user, pid and mount namespaces)" 'sandbox_ok true' \
      "run the SBX line of _sandbox.sh by hand to see why: the cgroup line above, the user manager not delegated memory and pids (systemd 249 or later delegates both to user@.service by default; an older one, or a drop-in without Delegate=memory pids, does not), a systemd older than 253 (no OOMPolicy for a scope: memory.oom.group stays 0), systemd-run, unshare (unprivileged user namespaces: kernel.unprivileged_userns_clone=1; AppArmor's apparmor_restrict_unprivileged_userns=0; a container needs a seccomp profile that permits them), or bwrap (a path in ATOM_SANDBOX_RO that does not exist)"
  for _a in "$ATOM_REVIEW_AGENT" ${ATOM_REVIEW_REFUTER_AGENT:+"$ATOM_REVIEW_REFUTER_AGENT"}; do
    chk "agent starts inside the sandbox ($_a --version)" 'sandbox_ok "$_a" --version' \
        "$_a does not start in the sandbox: bind where it is installed and configured with ATOM_SANDBOX_RO, or raise ATOM_SANDBOX_MEMORY / ATOM_SANDBOX_TASKS"
    chk "agent answers a one-word prompt inside the sandbox, run as a review runs it ($_a)" \
        'agent_ping "$_a" "$_sbx_dir.ping"; [ "$PING_CLASS" = ok ]' \
        "$_a started but gave no answer: the model endpoint (${ANTHROPIC_BASE_URL:-api.anthropic.com, the Claude Code default}) is down, refused the credential, or does not serve the agent's model; what it printed is in $_sbx_dir.ping and $_sbx_dir.ping.err"
    if [ "${PING_CLASS:-}" = ok ]; then rm -f "$_sbx_dir.ping" "$_sbx_dir.ping.err"; fi
  done
else
  echo "  ❌ the sandbox has no environment to start from (HOME unset or /)"; bad=$((bad+1))
fi
rm -rf "$_sbx_dir" "$_sbx_dir.status"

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
