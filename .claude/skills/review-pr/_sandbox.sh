# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# The sandbox every headless review agent runs in. Sourced by run_one.sh, which runs each
# finder and verifier in one, and by preflight.sh, which proves it can be set up.
#
# Why: the agents read untrusted PR content and run with --dangerously-skip-permissions,
# so a prompt-injected or erring agent may try anything a shell can. What an agent can
# reach decides what it can forge, so the reach is fixed here, not asked of the agent.
# One bubblewrap (bwrap) sandbox per agent, with:
#   - the system directories read-only (/usr /bin /sbin /lib* /etc), and nothing else of
#     the host but what is bound below; /tmp and $HOME are private, empty tmpfs mounts,
#     so ~/.git-credentials, gh's login and anything else in the home are not there;
#   - read-only: the repository the agent reviews in, the head and merge-target trees,
#     every input the script put in the agent's own directory (bound over its copy), and
#     ATOM_SANDBOX_RO (space-separated paths the agent program needs, e.g. where a
#     claude-glm install lives); by default the claude-glm config, when there is one;
#   - read-write: exactly one directory of the host, the agent's own; besides it only
#     the private /tmp and $HOME above, which are gone when the sandbox is. Everything
#     else, the sandbox's own root included, is read-only (--remount-ro /);
#   - an environment of named variables only (sandbox_env): the model backend's
#     (ANTHROPIC_*, CLAUDE_*), locale, proxy and PATH. No GH_TOKEN, GITHUB_*, ACTIONS_*,
#     ATOM_BOT_*, GH_CONFIG_DIR: nothing names a credential or where one is (run_one.sh
#     adds one, a live review's read-only job token; never a replay's);
#   - its own user, pid, ipc, uts and mount namespaces (cgroup where the kernel has one
#     to give), the host's network (the model backend is on it), --die-with-parent, and
#     the agent's time limit enforced inside it: when the agent ends, its timeout ends,
#     the sandbox's pid 1 exits and the kernel kills every process left in the namespace
#     before bwrap returns.
# What it does not cover: the network is shared, so an agent can reach the model backend,
# GitHub (anonymously, or with that job token), and any service listening on the host's
# loopback; and it can read the backend's own credentials (the variables and files
# above), which it needs.

# The variables an agent sees, as NAME=value words for `env -i`: SBX_ENV. Fails when there
# is no home to hide.
sandbox_env() {
  if [ -z "${HOME:-}" ] || [ "$HOME" = / ]; then
    echo "sandbox: HOME is '${HOME:-}', so the home that holds the credentials cannot be hidden" >&2
    return 1
  fi
  SBX_ENV=(HOME="$HOME" TMPDIR=/tmp)
  local v
  for v in $(compgen -e); do
    case "$v" in
      PATH|LANG|LANGUAGE|LC_*|TERM|TZ|USER|LOGNAME|XDG_CONFIG_HOME|IS_SANDBOX|PYTHONUTF8|\
      REVIEW_AUTO_VALIDATE|ANTHROPIC_*|CLAUDE_*|http_proxy|https_proxy|no_proxy|\
      HTTP_PROXY|HTTPS_PROXY|NO_PROXY)
        SBX_ENV+=("$v=${!v}") ;;
    esac
  done
}

# The argv that runs a command in an agent's sandbox: SBX. Append the command to it.
# bwrap writes the sandbox's pid 1 and pid namespace to fd 3 (--info-fd), which the
# caller opens on a file sandbox_reaped reads after the phase.
sandbox_argv() {  # <own dir> <inputs dir> <agent root> <seconds> [<read-only tree>...]
  local own="$1" inputs="$2" root="$3" secs="$4" p name
  shift 4
  SBX=(env -i "${SBX_ENV[@]}" bwrap --unshare-all --share-net --die-with-parent
       --new-session --info-fd 3)
  for p in /usr /bin /sbin /lib /lib32 /lib64 /etc; do SBX+=(--ro-bind-try "$p" "$p"); done
  SBX+=(--proc /proc --dev /dev --tmpfs /tmp --tmpfs "$HOME")
  if [ -n "${ATOM_SANDBOX_RO+set}" ]; then
    for p in $ATOM_SANDBOX_RO; do SBX+=(--ro-bind "$p" "$p"); done
  else
    p="${XDG_CONFIG_HOME:-$HOME/.config}/claude-glm"
    SBX+=(--ro-bind-try "$p" "$p")
  fi
  SBX+=(--ro-bind "$root" "$root")
  for p in "$@"; do SBX+=(--ro-bind "$p" "$p"); done
  SBX+=(--bind "$own" "$own")
  # Every input the script copied into the agent's directory is bound over its copy,
  # read-only, from the script's own: the agent reads them where it always did and can
  # change none of them.
  while IFS= read -r -d '' name; do
    if [ -f "$inputs/$name" ]; then SBX+=(--ro-bind "$inputs/$name" "$own/$name"); fi
  done < <(find "$own" -mindepth 1 -maxdepth 1 -type f -printf '%f\0')
  SBX+=(--remount-ro / --chdir "$root" -- timeout --kill-after=30 "$secs")
}

# 0 when no process of any sandbox these info files describe is still running: a
# sandbox's pid 1 is gone, or that pid now belongs to another namespace. A file bwrap
# never wrote to (it did not start) describes nothing that can run.
sandbox_reaped() {  # <info file>...
  python3 - "$@" <<'PY'
import json
import os
import sys

alive = []
for path in sys.argv[1:]:
    try:
        text = open(path, encoding="utf-8").read()
    except OSError:
        continue
    if not text.strip():
        continue
    info = json.loads(text)
    try:
        ns = os.readlink("/proc/%d/ns/pid" % info["child-pid"])
    except OSError:
        continue
    if ns == "pid:[%d]" % info["pid-namespace"]:
        alive.append(path)
if alive:
    print("sandbox still running: " + ", ".join(alive), file=sys.stderr)
sys.exit(1 if alive else 0)
PY
}
