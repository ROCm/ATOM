#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# Every bound of an agent's sandbox (_sandbox.sh) is ENFORCED, not only configured: in a
# real sandbox, an agent that allocates past ATOM_SANDBOX_MEMORY is killed; one that forks
# past ATOM_SANDBOX_TASKS is refused a task (EAGAIN); one that fills its tmpfs past
# ATOM_SANDBOX_FS gets ENOSPC; the tmpfs's pages count against the memory bound (a tmpfs
# far larger than it cannot be filled past it, with no swap); and a process the agent
# double-forks does not outlive the sandbox to touch the host's copy of its directory; and
# one that stops every process it can see (SIGSTOP) is still killed at its time limit,
# which no process in the sandbox holds; and with the controller itself stopped
# (_sandbox_run.py, whose timer that stops), the scope's RuntimeMaxSec ends it all.
#
# Each agent reports what it did as JSON lines on stdout, which reach the file below even
# when the agent is killed; the checks read them with json.loads and the sandbox's outcome
# record (_sandbox_run.py, sandbox_outcome). On a runner that cannot open a bounded sandbox (no cgroup v2, no delegated user
# manager) every case fails: the sandbox refuses, as it must, and this test does not skip.
# Usage: bash _bounds_test.sh <skill dir>; exit 0 when every case holds.
set -uo pipefail
S="$1"
# Sandboxes are opened in a run's slice: this runs as one (_run.sh).
[ -n "${REVIEW_PR_RUN:-}" ] || exec bash "$S/_run.sh" bash "${BASH_SOURCE[0]}" "$@"
T=$(mktemp -d)
. "$S/_sandbox.sh"
sandbox_env || { echo "  ❌ no sandbox environment"; exit 1; }
MiB=$((1 << 20))

run() {  # <case> <memory> <tasks> <fs> <python code> [<seconds>]: the outcome to
  # T/<case>.rc, lines to T/<case>.jsonl, the seconds it took to T/<case>.took
  # Through a pipe: it closes only when every process holding it has exited, so a line a
  # process prints after the sandbox has returned still lands, and shows it survived.
  local own="$T/$1.own" t0; mkdir -p "$own"
  ATOM_SANDBOX_MEMORY="$2" ATOM_SANDBOX_TASKS="$3" ATOM_SANDBOX_FS="$4" \
    sandbox_argv "$own" "$T" "${6:-60}"
  t0=$(date +%s)
  "${SBX[@]}" python3 -I -u -c "$5" 2> "$T/$1.err" | cat > "$T/$1.jsonl"
  echo $(( $(date +%s) - t0 )) > "$T/$1.took"
  sandbox_outcome "$SBX_STATUS" > "$T/$1.rc"
}

# Memory: anonymous memory past MemoryMax, with no swap, is OOM-killed by the kernel.
run memory $((128 * MiB)) 256 $((64 * MiB)) '
import json
held = []
for i in range(64):
    held.append(bytearray(16 << 20))  # 1 GiB in all, every page touched
    print(json.dumps({"held_mib": 16 * (i + 1)}))
print(json.dumps({"done": True}))'

# Tasks: a fork past TasksMax fails with EAGAIN inside the sandbox.
run tasks $((512 * MiB)) 64 $((64 * MiB)) '
import json, os, signal
kids, err = [], None
for _ in range(200):
    try:
        pid = os.fork()
    except OSError as exc:
        err = exc.errno
        break
    if pid == 0:
        signal.pause()
    kids.append(pid)
for k in kids:
    os.kill(k, signal.SIGKILL)
print(json.dumps({"forked": len(kids), "errno": err}))'

# The tmpfs: writing past ATOM_SANDBOX_FS gets ENOSPC (the memory bound far above it).
run fs $((1024 * MiB)) 256 $((64 * MiB)) '
import json
n, err = 0, None
try:
    with open("/tmp/fill", "wb") as fh:
        for n in range(1, 256):
            fh.write(b"x" * (1 << 20))
            fh.flush()
except OSError as exc:
    err = exc.errno
print(json.dumps({"failed_at_mib": n, "errno": err}))'

# The tmpfs's pages are charged to the scope: 1 GiB of tmpfs under 128 MiB of memory.
run tmpfs $((128 * MiB)) 256 $((1024 * MiB)) '
import json
with open("/tmp/fill", "wb") as fh:
    for n in range(1, 1024):
        fh.write(b"x" * (1 << 20))
        fh.flush()
        print(json.dumps({"tmpfs_mib": n}))
print(json.dumps({"done": True}))'

# No process outlives the sandbox: a grandchild, detached in a session of its own, keeps
# writing into the agent's directory for two seconds, then says it outlived it; the agent
# exits at once. It never says so, and what the host directory holds when the sandbox
# returns is what it holds a second later.
run linger $((512 * MiB)) 256 $((64 * MiB)) "
import json, os, pathlib, time
own = pathlib.Path('$T/linger.own')
if os.fork() == 0:
    os.setsid()
    if os.fork() == 0:
        for i in range(400):
            (own / f'late-{i}').write_text('x')
            time.sleep(0.005)
        print(json.dumps({'grandchild': 'outlived the sandbox'}))
        os._exit(0)
    os._exit(0)
time.sleep(0.2)
print(json.dumps({'agent': 'exited'}))"
ls -A "$T/linger.own" > "$T/linger.at_return"
python3 -c 'import time; time.sleep(1)'
ls -A "$T/linger.own" > "$T/linger.later"

# A session of its own (bwrap --new-session): its session's leader is in the sandbox's
# pid namespace, so getsid() names it; in the runner's session the leader is outside,
# and getsid() is 0 (no terminal of the runner's to push input into, TIOCSTI).
run session $((512 * MiB)) 256 $((64 * MiB)) '
import json, os
print(json.dumps({"sid": os.getsid(0)}))'

# No capability, whatever bwrap keeps by default for uid 0 (--cap-drop ALL): the
# effective set the kernel reports for the agent (proc(5), CapEff) is empty.
run caps $((512 * MiB)) 256 $((64 * MiB)) '
import json
eff = [line.split()[1] for line in open("/proc/self/status") if line.startswith("CapEff:")]
print(json.dumps({"cap_eff": int(eff[0], 16)}))'

# The time limit holds against an agent that stops every process it can see: it is no
# process in the sandbox. Stopped, nothing inside can end it; it is killed at 2 seconds.
run stopped $((512 * MiB)) 256 $((64 * MiB)) "
import json, os, pathlib, signal, time
own = pathlib.Path('$T/stopped.own')
for pid in os.listdir('/proc'):
    if pid.isdigit() and int(pid) != os.getpid():
        try:
            os.kill(int(pid), signal.SIGSTOP)
        except OSError:
            pass
print(json.dumps({'stopped': True}))
time.sleep(8)
(own / 'late').write_text('x')
print(json.dumps({'agent': 'outlived its limit'}))" 2
ls -A "$T/stopped.own" > "$T/stopped.at_return"

# The controller stopped: something SIGSTOPs _sandbox_run.py itself, whose timer is then
# no timer. The scope's RuntimeMaxSec (2s limit + 1s grace) still ends the whole sandbox,
# by systemd, with nothing of it left: no process, no unit.
mkdir -p "$T/controller.own"
ATOM_SANDBOX_GRACE=1 sandbox_argv "$T/controller.own" "$T" 2
t0=$(date +%s)
"${SBX[@]}" python3 -I -u -c "
import json, pathlib, time
print(json.dumps({'started': True}))
time.sleep(20)
pathlib.Path('$T/controller.own/late').write_text('x')
print(json.dumps({'agent': 'outlived its scope'}))" > "$T/controller.jsonl" 2> "$T/controller.err" &
ctl=$!   # systemd-run, env and unshare exec: this is _sandbox_run.py
python3 - "$SBX_STATUS" <<'PY'
import json, sys, time
deadline = time.monotonic() + 30
while time.monotonic() < deadline:
    try:
        if json.load(open(sys.argv[1]))["phase"] == "running":
            break
    except (OSError, ValueError):
        pass
    time.sleep(0.1)
PY
kill -STOP "$ctl"
# Bounded: were the scope never ended, this kills it at 30s, and `took` says so.
{ python3 -c 'import time; time.sleep(30)'; kill -KILL "$ctl" 2>/dev/null; } &
wait "$ctl"
echo $(( $(date +%s) - t0 )) > "$T/controller.took"
sandbox_outcome "$SBX_STATUS" > "$T/controller.rc"
{ pgrep -u "$(id -u)" -af -- "$T/controller.own" || true; } > "$T/controller.left"
{ sandbox_units "$SBX_UNIT" || echo "(the user manager did not list it)"; } >> "$T/controller.left"

python3 - "$T" "$MiB" <<'PY'
import errno, json, pathlib, sys

T, MiB = pathlib.Path(sys.argv[1]), int(sys.argv[2])
fails = 0


def facts(case):
    rc = (T / f"{case}.rc").read_text().strip()
    rows = [json.loads(x) for x in (T / f"{case}.jsonl").read_text().splitlines() if x]
    return rc, rows


def check(name, ok, case):
    global fails
    if ok:
        print(f"  ✅ {name}")
        return
    fails = 1
    rc, rows = facts(case)
    err = (T / f"{case}.err").read_text()[-600:]
    print(f"  ❌ {name}: outcome {rc}, reported {rows[-3:]}, stderr: {err!r}")


rc, rows = facts("memory")
held = max((r.get("held_mib", 0) for r in rows), default=0)
# It ran (it held 16 MiB), was killed, and never held more than the bound.
check("memory: an agent past ATOM_SANDBOX_MEMORY is OOM-killed at it",
      rc == "killed" and 16 <= held <= 128 and {"done": True} not in rows, "memory")

rc, rows = facts("tasks")
check("tasks: a fork past ATOM_SANDBOX_TASKS is refused with EAGAIN",
      rc == "agent:0" and rows and rows[-1]["errno"] == errno.EAGAIN and rows[-1]["forked"] < 64,
      "tasks")

rc, rows = facts("fs")
# 64 MiB of tmpfs: the MiB that fails is the 65th at the latest.
check("fs: a write past ATOM_SANDBOX_FS gets ENOSPC",
      rc == "agent:0" and rows and rows[-1]["errno"] == errno.ENOSPC and rows[-1]["failed_at_mib"] <= 65,
      "fs")

rc, rows = facts("tmpfs")
filled = max((r.get("tmpfs_mib", 0) for r in rows), default=0)
check("tmpfs: its pages count against ATOM_SANDBOX_MEMORY (the writer is killed near it)",
      rc == "killed" and 16 <= filled <= 128 and {"done": True} not in rows, "tmpfs")

rc, rows = facts("linger")
at_return = (T / "linger.at_return").read_text()
check("linger: no process of the sandbox outlives it, or writes to the host's directory after",
      rc == "agent:0" and rows == [{"agent": "exited"}] and (T / "linger.later").read_text() == at_return,
      "linger")

rc, rows = facts("session")
check("session: the agent runs in a session of its own, its leader inside the sandbox",
      rc == "agent:0" and len(rows) == 1 and rows[0]["sid"] > 0, "session")

rc, rows = facts("caps")
check("caps: the agent holds no capability", rc == "agent:0" and rows == [{"cap_eff": 0}], "caps")

rc, rows = facts("stopped")
took = int((T / "stopped.took").read_text())
check("stopped limit: an agent that stops every process it sees is killed at its limit",
      rc == "timeout" and rows == [{"stopped": True}] and took <= 6
      and (T / "stopped.at_return").read_text() == "", "stopped")

rc, rows = facts("controller")
took = int((T / "controller.took").read_text())
check("stopped controller: the scope's RuntimeMaxSec ends the sandbox, nothing of it left",
      rc == "killed" and rows == [{"started": True}] and took <= 10
      and (T / "controller.left").read_text() == ""
      and not (T / "controller.own" / "late").exists(), "controller")
sys.exit(fails)
PY
rc=$?
rm -rf "$T"
exit "$rc"
