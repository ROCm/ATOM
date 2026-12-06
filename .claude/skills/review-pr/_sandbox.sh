# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# The sandbox every headless review agent runs in. Sourced by _run_lib.sh, whose
# run_panel runs each finder and verifier in one, and so by run_one.sh and preflight.sh,
# which proves it can be set up.
#
# Why: the agents read untrusted PR content and run with --dangerously-skip-permissions,
# so a prompt-injected or erring agent may try anything a shell can. What an agent can
# reach decides what it can forge, so the reach is fixed here, not asked of the agent.
# One bubblewrap (bwrap) sandbox per agent, with:
#   - the system directories read-only (/usr /bin /sbin /lib* /etc), and nothing else of
#     the host but what is bound below; /tmp and $HOME private and empty, so
#     ~/.git-credentials, gh's login and anything else in the home are not there, and the
#     agent still has a home to write its own state in;
#   - read-only: the repository the agent reviews in, the head and merge-target trees,
#     and ATOM_SANDBOX_RO (space-separated paths the agent program needs, e.g. where a
#     claude-glm install lives); by default the claude-glm config, when there is one;
#   - read-write: exactly one directory of the host, the agent's own, and that as a copy
#     (_sandbox_run.py): the agent writes into a tmpfs of ATOM_SANDBOX_FS bytes that
#     holds its /tmp, its $HOME and the copy, and what it left there is copied back once
#     it has exited. What the script put there are copies too: the gate reads the run's
#     facts from WORK, which no agent can reach. Everything else, the sandbox's own root
#     included, is read-only (--remount-ro /);
#   - an environment of named variables only (sandbox_env): the model backend's
#     (ANTHROPIC_*, and the two CLAUDE_ switches run_one.sh sets), locale, proxy and
#     PATH. No GH_TOKEN, GITHUB_*, ACTIONS_*, ATOM_BOT_*, GH_CONFIG_DIR: nothing names a
#     credential or where one is (run_one.sh adds one, a live review's read-only job
#     token; never a replay's);
#   - its own cgroup v2 scope (systemd-run --user --scope): memory, the tmpfs's pages
#     included, at most ATOM_SANDBOX_MEMORY bytes, and at most ATOM_SANDBOX_TASKS tasks,
#     for the whole sandbox and whatever it starts, however detached, and no swap.
#     _sandbox_run.py reads the limits back from the kernel and refuses to start the
#     agent unless they hold, so a runner without cgroup v2 and a delegated user manager
#     runs no sandbox (RUNNER-SETUP.md 'Agent sandbox'). That bounds the address space
#     a process can use and the tmpfs bounds every file it can write, so there is no
#     per-process limit besides; _bounds_test.sh shows each bound enforced;
#   - its own user, pid, ipc, uts and mount namespaces (cgroup where the kernel has one
#     to give), no capability in them (--cap-drop ALL, whatever bwrap's version keeps
#     by default for uid 0), a session of its own (--new-session: no terminal of the
#     runner's to inject into), --die-with-parent, and the agent's time limit enforced
#     outside it (_sandbox_run.py, which SIGKILLs the namespace's pid 1 past it): when the
#     agent ends or is killed, the sandbox's pid 1 is gone and the kernel kills and reaps
#     every process left in the namespace before bwrap returns, so none outlives its
#     phase; and none had the host's copy of its directory in reach (_panel_test.sh's
#     linger cases, _bounds_test.sh's stopped-limit case);
#   - a lifetime its scope owns, not the process tree: the scope is a unit of its own
#     name, SBX_UNIT (review-pr-<run>-<label>.scope: <run> the id of the run it is in,
#     REVIEW_PR_RUN, _run.sh; <label> its directory's name), in that run's slice, with
#     RuntimeMaxSec its time limit plus ATOM_SANDBOX_GRACE (default 120s) and KillSignal
#     SIGKILL, so systemd ends it even with _sandbox_run.py stopped; a run stops every
#     unit of it when it ends however it ends (_run.sh, run_end), a run that was itself
#     SIGKILLed has its slice stopped by the next run's start or preflight.sh
#     (sandbox_sweep), and an attempt's scope is ended before the next attempt takes
#     its name (sandbox_end). No sandbox is built outside a run. The parent chain --
#     _sandbox_run.py dies with the shell that launched it, bwrap with it -- is the
#     first line only (_sandbox_run.py step 0);
#   - the network: a live review's agents share the host's and its resolver (they read
#     CI runs and PR state on GitHub, K1 K5); a replay's (SBX_MODEL) have a network
#     namespace of their own (_sandbox_run.py), a loopback and nothing else, whose one
#     way out is _sandbox_run.py's relay to the model endpoint ANTHROPIC_BASE_URL names
#     (_sandbox_net.py): GitHub, the host's loopback and the rest of the network are out
#     of reach (_net_test.sh).
#   - what happened to it in an outcome record, SBX_STATUS, outside its reach: whether the
#     agent ran, and its exit code, timed out, or was killed (_sandbox_run.py, read with
#     sandbox_outcome); its exit code says none of it.
# What it does not cover: a live review's agents can reach GitHub (anonymously, or with
# that job token) and any service listening on the host's loopback; every agent can
# read the backend's own credentials (the variables and files above), which it needs.

_SBX_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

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
      ANTHROPIC_*|CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT|CLAUDE_GLM_QUIET|\
      http_proxy|https_proxy|no_proxy|HTTP_PROXY|HTTPS_PROXY|NO_PROXY)
        SBX_ENV+=("$v=${!v}") ;;
    esac
  done
}

# The argv that runs a command in an agent's sandbox: SBX, and its outcome record,
# SBX_STATUS (<own dir>.status/outcome.json: a directory beside it, so no copy of the
# run's top-level files takes it, never in the sandbox). Append
# the command to SBX. SBX_MODEL, when set ("<host> <port>", sandbox_model), is a sandbox
# with no network of its own: _sandbox_run.py gives it a namespace holding a loopback
# alone, its one way out a relay to that model endpoint (_sandbox_net.py), and no proxy
# variable (nothing but the relay to reach). Unset, the sandbox shares the host's
# network. bwrap shares the namespace _sandbox_run.py runs it in either way (--share-net).
# SBX is run by the shell that built it: _sandbox_run.py goes no further unless that
# shell ($BASHPID here) is its parent (run_agent's subshell execs it, so it is).
sandbox_argv() {  # <own dir> <agent root> <seconds> [<read-only tree>...]
  local own="$1" root="$2" secs="$3" p e
  local mem="${ATOM_SANDBOX_MEMORY:-8589934592}" tasks="${ATOM_SANDBOX_TASKS:-1024}"
  local grace="${ATOM_SANDBOX_GRACE:-120}"
  local mhost=- mport=- envs=("${SBX_ENV[@]}")
  shift 3
  SBX=()
  if [ -z "${REVIEW_PR_RUN:-}" ]; then
    echo "sandbox: not in a run, so no slice to put the sandbox in: start it with _run.sh" >&2
    return 1
  fi
  if [ -n "${SBX_MODEL:-}" ]; then
    read -r mhost mport <<< "$SBX_MODEL"
    envs=()
    for e in "${SBX_ENV[@]}"; do
      case "${e%%=*}" in http_proxy|https_proxy|no_proxy|HTTP_PROXY|HTTPS_PROXY|NO_PROXY) ;; *) envs+=("$e") ;; esac
    done
  fi
  # OOMPolicy=kill: an OOM kill in the scope kills all of it (memory.oom.group),
  # _sandbox_run.py included, whose record then says the agent was killed; the default
  # for a scope, stop, would TERM it and look like any failure.
  SBX_STATUS="$own.status/outcome.json"; mkdir -p "$own.status"
  SBX_UNIT="$(sandbox_prefix)$(systemd-escape -- "${own##*/}").scope"
  SBX=(systemd-run --user --scope --quiet --collect --slice="$(run_slice)" --unit="$SBX_UNIT"
       -p MemoryMax="$mem" -p MemorySwapMax=0 -p TasksMax="$tasks" -p OOMPolicy=kill
       -p RuntimeMaxSec=$((secs + grace)) -p KillSignal=SIGKILL --
       env -i "${envs[@]}"
       unshare --user --map-root-user --mount --propagation private --
       python3 -I "$_SBX_HERE/_sandbox_run.py" "$BASHPID" "$SBX_STATUS" "$secs" "$mem" "$tasks"
       "${ATOM_SANDBOX_FS:-2147483648}" "$own" "$mhost" "$mport" --
       bwrap --unshare-all --share-net --die-with-parent --new-session --cap-drop ALL)
  for p in /usr /bin /sbin /lib /lib32 /lib64 /etc; do SBX+=(--ro-bind-try "$p" "$p"); done
  if [ "$mhost" != - ]; then
    # _sandbox_run.py writes it into the agent's filesystem before bwrap runs.
    SBX+=(--ro-bind "$own.fs/net/hosts" /etc/hosts)
  else
    # The host's network, and its resolver: /etc/resolv.conf may be a link to a file
    # outside /etc (systemd-resolved's stub under /run), which nothing else here binds.
    p=$(readlink -f /etc/resolv.conf) || p=""
    case "$p" in ""|/etc/*) ;; *) SBX+=(--ro-bind-try "$p" "$p") ;; esac
  fi
  SBX+=(--proc /proc --dev /dev --bind "$own.fs/tmp" /tmp --bind "$own.fs/home" "$HOME")
  if [ -n "${ATOM_SANDBOX_RO+set}" ]; then
    for p in $ATOM_SANDBOX_RO; do SBX+=(--ro-bind "$p" "$p"); done
  else
    p="${XDG_CONFIG_HOME:-$HOME/.config}/claude-glm"
    SBX+=(--ro-bind-try "$p" "$p")
  fi
  SBX+=(--ro-bind "$root" "$root")
  for p in "$@"; do SBX+=(--ro-bind "$p" "$p"); done
  SBX+=(--bind "$own" "$own")
  SBX+=(--remount-ro / --chdir "$root" --)
}

# The run this process belongs to (_run.sh): REVIEW_PR_RUN, its id. Its units' names:
# the start of each but its own, review-pr-<id>-; its slice; its own unit, active while
# the run is live.
sandbox_prefix() {
  printf 'review-pr-%s-' "${REVIEW_PR_RUN:?not in a run: start it with _run.sh}"
}
run_slice() {
  printf 'review-pr-%s.slice' "${REVIEW_PR_RUN:?not in a run: start it with _run.sh}"
}
run_unit() {
  printf 'review-pr-%s.scope' "${REVIEW_PR_RUN:?not in a run: start it with _run.sh}"
}

# True while this run is live: its own unit is active, as the user manager says.
run_live() {
  systemctl --user is-active --quiet -- "$(run_unit)"
}

# End the scopes <unit pattern> names, whole: every process in them SIGKILLed by its
# cgroup, then the units stopped. A unit already gone is the usual case, not an error.
sandbox_end() {  # <unit pattern>
  systemctl --user kill --signal=SIGKILL -- "$1" 2>/dev/null || true
  systemctl --user stop -- "$1" 2>/dev/null || true
}

# End everything this run does (_run.sh, however its command ends): its slice stopped
# whole, by cgroup, its work's processes TERMed first (run_one.sh's signal trap
# classifies the run) and killed past the scope's stop timeout, its agents' scopes
# SIGKILLed.
run_end() {
  systemctl --user stop -- "$(run_slice)" 2>/dev/null || true
}

# The loaded units <pattern> names, one a line, as the user manager lists them (D-Bus
# ListUnitsByPatterns, its JSON read with json.loads).
sandbox_units() {  # <pattern>
  busctl --user --json=short call org.freedesktop.systemd1 /org/freedesktop/systemd1 \
      org.freedesktop.systemd1.Manager ListUnitsByPatterns asas 0 1 "$1" \
    | python3 -I -c 'import json, sys; print("".join(u[0] + "\n" for u in json.load(sys.stdin)["data"][0]), end="")'
}

# Stop, whole, the slice of every run that is over: a run SIGKILLed (the job's hard cap)
# ends nothing itself, and its work's jobs and its agents' scopes would live on. A run
# is over when its own unit (review-pr-<id>.scope, the holder of review-pr-<id>.slice)
# is not active, as the user manager says; a live run's units are its own.
sandbox_sweep() {
  local slices s
  slices=$(sandbox_units 'review-pr-*.slice') || {
    echo "sandbox: the user manager did not list the review-pr runs; none swept (each agent's scope still ends at its RuntimeMaxSec)" >&2
    return 0
  }
  while IFS= read -r s; do
    [ -n "$s" ] || continue
    systemctl --user is-active --quiet -- "${s%.slice}.scope" \
      || systemctl --user stop -- "$s" 2>/dev/null || true
  done <<< "$slices"
}

# The class of what the sandbox whose record is <status file> says happened:
# agent:<code>, timeout, setup or killed (_sandbox_run.py classify).
sandbox_outcome() {  # <status file>
  python3 -I "$_SBX_HERE/_sandbox_run.py" outcome "$1"
}

# Run a command in SBX; true when the agent ran in it and exited 0, by its outcome record.
# Its scope is ended after, so the next use of SBX can take the unit's name.
sandbox_ok() {  # <command...>
  rm -f "$SBX_STATUS"
  "${SBX[@]}" "$@" || true
  sandbox_end "$SBX_UNIT"
  [ "$(sandbox_outcome "$SBX_STATUS")" = agent:0 ]
}

# SBX_MODEL for a sandbox whose one way out is the model endpoint ANTHROPIC_BASE_URL
# names: "<host> <port>", as urllib.parse reads the URL. Fails, saying why, when it
# names none (claude-glm's tunnel resolves an endpoint of its own, which the sandbox
# cannot know) or one no name can point at the sandbox's loopback.
sandbox_model() {
  SBX_MODEL=$(python3 -I "$_SBX_HERE/_sandbox_net.py" endpoint "${ANTHROPIC_BASE_URL:-}")
}
