#!/usr/bin/env bash
# Runner preflight self-check: run once after the runner is installed to confirm the
# environment a PR review needs is present. All green = atom-bot review runs end to end
# on trigger. Fix any red per its hint. Read-only, changes nothing.
#   bash .claude/skills/review-pr/preflight.sh
# Run it as the same user the runner runs as (claude-glm config is per-user).
set -uo pipefail
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # the review-pr skill dir
ok=0; bad=0
. "$S/_run_lib.sh"   # preflight_prompts, and the sandbox _sandbox.sh builds
chk() { if eval "$2" >/dev/null 2>&1; then echo "  ✅ $1"; ok=$((ok+1)); else echo "  ❌ $1 — $3"; bad=$((bad+1)); fi; }

echo "=== atom-review-bot runner preflight (user=$(whoami)) ==="

echo "[skill scripts present]"
for s in fetch.sh _fetch_lib.sh triage.py _scope.py render.sh run_one.sh _run_lib.sh _collect.py _publish.py _notify.py _panel.py _atom_triage.py _asof.py _sandbox.sh _sandbox_run.py _sandbox_reaped.py; do
  chk "$s present" "[ -f '$S/$s' ]" "missing $S/$s"
done

echo "[check_prompts]"
# Drift is two of check_prompts' checks; naming them all "drift" sends the reader to
# regenerate files that were never the problem. Print what it said.
preflight_prompts "$S"

echo "[tooling guards]"
st=$(bash "$S/selftest.sh" 2>&1); st_rc=$?
if [ "$st_rc" -eq 0 ]; then
  echo "  ✅ guards hold -- $(printf '%s\n' "$st" | tail -1 | tr -d '=' | sed 's/^ *//')"; ok=$((ok+1))
else
  echo "  ❌ selftest.sh failed — run it directly to see which guard broke"; bad=$((bad+1))
fi
# A check that did not run is not a check that passed. selftest says out loud when it has to
# skip one; suppressing its output here would turn that back into the silent green this whole
# exercise exists to remove.
printf '%s\n' "$st" | grep '⚠' | sed 's/^[[:space:]]*/     /'

echo "[runtime]"
chk "python3 available" "command -v python3" "install python3"
chk "git available" "command -v git" "install git"
chk "curl available" "command -v curl" "install curl"
chk "gh available" "command -v gh" "install GitHub CLI (gh) — fetch.sh Step 1 calls it"
chk "gh knows baseRefOid (recent enough)" "gh pr view --help 2>&1 | grep -q baseRefOid" "gh too old: 'gh pr view --json ...,baseRefOid' fails and fetch.sh aborts at Step 1 (seen on gh 2.23.0). Install a current gh (>= 2.24)."

echo "[headless agent + model endpoint]"
if [ -n "${ATOM_REVIEW_AGENT:-}" ]; then
  # Direct-agent mode: a standalone claude pointed at an on-box model endpoint. This is NOT what
  # RUNNER-SETUP.md provisions here -- this box reaches its model over the network (the AMD
  # gateway, then box308's GLM-5.3), so .env leaves ATOM_REVIEW_AGENT unset and run_one.sh falls
  # through to its own claude-glm default. If this check is green, something set
  # ATOM_REVIEW_AGENT; check exactly what run_one.sh will use, not claude-glm.
  chk "ATOM_REVIEW_AGENT runnable ($ATOM_REVIEW_AGENT)" "[ -x '$ATOM_REVIEW_AGENT' ] || command -v '$ATOM_REVIEW_AGENT'" "ATOM_REVIEW_AGENT is not executable / not on PATH"
  chk "ANTHROPIC_BASE_URL set" "[ -n \"\${ANTHROPIC_BASE_URL:-}\" ]" "set ANTHROPIC_BASE_URL to the on-box model endpoint (see RUNNER-SETUP.md)"
  if [ -n "${ANTHROPIC_BASE_URL:-}" ]; then
    chk "model endpoint answers ($ANTHROPIC_BASE_URL)" "curl -s -m 8 --noproxy '*' \"\$ANTHROPIC_BASE_URL/v1/models\" | grep -q ." "no model server responding at ANTHROPIC_BASE_URL"
  fi
else
  # Tunnel mode: the claude-glm wrapper resolves a remote GLM.
  chk "claude-glm on PATH" "command -v claude-glm" "install/symlink claude-glm, or set ATOM_REVIEW_AGENT + ANTHROPIC_BASE_URL (direct-agent mode)"
  chk "claude-glm has endpoint config" "[ -r \"\${XDG_CONFIG_HOME:-\$HOME/.config}/claude-glm/endpoints.conf\" ]" "this user is missing ~/.config/claude-glm/ (endpoints + ssh key)"
  if command -v claude-glm >/dev/null 2>&1; then
    where="$(timeout 40 claude-glm --where 2>/dev/null | head -1)"
    chk "GLM endpoint resolves" "[ -n '$where' ]" "no endpoint in endpoints.conf can generate a token"
    [ -n "$where" ] && echo "     -> ${where%%$'\t'*}"
  fi
fi

echo "[agent sandbox]"
# run_one.sh refuses to start an agent outside its sandbox (_sandbox.sh), and refuses a
# sandbox its cgroup does not bound (_sandbox_run.py), so a box that fails any line here
# runs no review at all (RUNNER-SETUP.md 'Agent sandbox'). After bwrap, four lines are
# what the bound needs, each checked the way RUNNER-SETUP.md says to check it by hand;
# then one is built, as run_one does, and each configured agent started inside it: an
# agent installed or configured outside the system directories needs ATOM_SANDBOX_RO.
_uid=$(id -u)
_userd="/sys/fs/cgroup/user.slice/user-$_uid.slice/user@$_uid.service"
chk "bwrap available ($(bwrap --version 2>/dev/null || echo none))" "command -v bwrap" \
    "install bubblewrap (>= 0.4): every finder and verifier runs in its own bwrap sandbox"
chk "cgroup v2 unified hierarchy (stat -fc %T /sys/fs/cgroup: $(stat -fc %T /sys/fs/cgroup 2>/dev/null))" \
    '[ "$(stat -fc %T /sys/fs/cgroup)" = cgroup2fs ]' \
    "this box mounts cgroup v1, where no unprivileged sandbox can be bounded: boot the host with systemd.unified_cgroup_hierarchy=1"
chk "a systemd user manager answers ($(systemctl --version 2>/dev/null | head -1); 249 or later)" \
    "systemctl --user show-environment" \
    "no user manager for $(id -un): enable linger (below), and give the runner XDG_RUNTIME_DIR=/run/user/$_uid in its .env"
chk "the user manager is delegated memory and pids ($_userd/cgroup.controllers)" \
    "grep -qw memory '$_userd/cgroup.controllers' && grep -qw pids '$_userd/cgroup.controllers'" \
    "systemd 249 or later delegates both to user@.service by default; an older one, or a drop-in without Delegate=memory pids, does not"
chk "linger is on for $(id -un) (/var/lib/systemd/linger/$(id -un))" \
    "[ -e '/var/lib/systemd/linger/$(id -un)' ]" \
    "sudo loginctl enable-linger $(id -un): the runner runs outside any login session, and only linger keeps its user manager up"
_sbx_dir=$(mktemp -d)
if sandbox_env; then
  sandbox_argv "$_sbx_dir" "$(git -C "$S" rev-parse --show-toplevel)" 60
  chk "a bounded sandbox opens (its cgroup scope, user, pid and mount namespaces)" '"${SBX[@]}" true 3>/dev/null' \
      "run the SBX line of _sandbox.sh by hand to see why: the cgroup line above, systemd-run, unshare (unprivileged user namespaces: kernel.unprivileged_userns_clone=1; AppArmor's apparmor_restrict_unprivileged_userns=0; a container needs a seccomp profile that permits them), or bwrap (a path in ATOM_SANDBOX_RO that does not exist)"
  for _a in "${ATOM_REVIEW_AGENT:-claude-glm}" ${ATOM_REVIEW_REFUTER_AGENT:+"$ATOM_REVIEW_REFUTER_AGENT"}; do
    chk "agent starts inside the sandbox ($_a --version)" '"${SBX[@]}" "$_a" --version 3>/dev/null' \
        "$_a does not start in the sandbox: bind where it is installed and configured with ATOM_SANDBOX_RO, or raise ATOM_SANDBOX_MEMORY / ATOM_SANDBOX_TASKS / ATOM_SANDBOX_AS"
  done
else
  echo "  ❌ the sandbox has no environment to start from (HOME unset or /)"; bad=$((bad+1))
fi
rm -rf "$_sbx_dir"

echo "[persistence]"
# Match the runner registered for THIS repo. A box registered for several repos lists several
# units, and checking whichever sorts first can report green for someone else's runner -- or red
# for a correctly installed one. Fall back to the user scope, where svc.sh puts it without sudo.
# `show -p Restart` is parsed rather than `--value`, which needs systemd >= 230.
scope=""
svc=$(systemctl list-unit-files 'actions.runner.*ATOM*' --no-legend 2>/dev/null | awk '{print $1; exit}')
if [ -z "$svc" ]; then
  svc=$(systemctl --user list-unit-files 'actions.runner.*ATOM*' --no-legend 2>/dev/null | awk '{print $1; exit}')
  [ -n "$svc" ] && scope="--user"
fi
[ -n "$svc" ] && echo "     unit: $svc${scope:+ (user scope)}"
chk "runner is a systemd service (survives reboot and crash)" \
    "[ -n \"$svc\" ] && systemctl $scope is-enabled \"$svc\" >/dev/null 2>&1 && [ \"\$(systemctl $scope show -p Restart \"$svc\" 2>/dev/null | cut -d= -f2)\" = always ]" \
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
