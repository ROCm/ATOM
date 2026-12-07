# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The part of an agent's sandbox between its cgroup and bwrap (_sandbox.sh).

    python3 -I _sandbox_run.py <parent pid> <status file> <seconds> <memory> <tasks> \
        <fs bytes> <own dir> <exits> -- <bwrap argv...>
    python3 -I _sandbox_run.py outcome <status file>
    python3 -I _sandbox_run.py tether <parent pid> <started file> -- <command...>

(<exits>: the sandbox's ways out, JSON [[host, port], ...], `[]` for none, _sandbox_net.py;
`tether` runs a command that dies with its parent and says it started, see tether()).
It runs in the agent's own systemd scope (memory.max <memory> bytes, pids.max <tasks>)
and in a user and mount namespace of its own (unshare -Urm), and:

0. first of all, dies with its parent (PR_SET_PDEATHSIG, SIGKILL), and goes no further
   when its parent is not <parent pid>, the shell that launched it: that one died before
   the setting was made, so nothing would end this process with it. bwrap dies with this
   process in turn (--die-with-parent), and the sandbox's pid 1 with bwrap. That chain is
   the first line only: what owns the sandbox's lifetime is its scope, a unit of its own
   name (_sandbox.sh SBX_UNIT) in its run's slice, which the run stops whole when it
   ends, however it ends (_run.sh), and which systemd itself stops past its
   RuntimeMaxSec, with this process stopped or gone;
1. refuses to go on unless the kernel says this process is in a cgroup v2 cgroup of its
   own whose memory.max and pids.max are at most what was asked, memory.swap.max 0
   (no swap past memory.max) and memory.oom.group 1 (an OOM kill takes all of it, this
   process included): on cgroup v1, or where the user's systemd was not delegated those
   controllers, systemd-run starts the scope and enforces nothing, so a sandbox there
   would be unbounded;
2. on SIGINT or SIGTERM (a Ctrl-C reaches the whole process group; the run, or systemd,
   stopping it), kills the sandbox and records the outcome `stopped`: the run was
   stopped, which is not a sandbox that failed;
3. mounts one tmpfs of <fs bytes> at <own dir>.fs, private to its mount namespace, with
   the sandbox's /tmp, its $HOME and its own directory in it: everything an agent can
   write is in that one bounded filesystem, its pages charged to the scope's memory;
4. writes the sandbox's /etc/hosts into <own dir>.fs/net, moves its main thread into a
   network namespace of its own holding a loopback alone, which bwrap shares
   (--share-net), binds each exit's port there, and relays what connects to it to
   that exit and nowhere else (_sandbox_net.py); an exit with no listener bound stops
   it. Every sandbox has this network, a live review's as a replay's: they differ
   only in their exits (_sandbox.sh sandbox_exits);
5. copies <own dir> in, binds the copy over <own dir>, runs bwrap, and after bwrap has
   exited copies what the agent left there back into <own dir>, emptied first. The copy
   is `cp -a` from a tree no process writes any more into an empty directory, so a link
   the agent made is copied as a link and nothing is written through one. No process
   of the sandbox outlives bwrap: they are all in its pid namespace, and the kernel
   kills every one of them, and reaps them, before the namespace's pid 1 is gone; and
   none of them ever had the host's <own dir> in reach, only the copy;
6. enforces the agent's time limit, <seconds>, from here, outside the sandbox's pid
   namespace: past it, the namespace's pid 1 (bwrap's --json-status-fd `child-pid`) is
   SIGKILLed from this namespace, which no process of the sandbox can see (an agent that
   SIGSTOPs every process it sees is still killed at its limit: _sandbox_test.py,
   _bounds_test.sh's stopped limit).

What happened is in <status file> (not in the sandbox's reach), replaced whole at each
step: {"phase": "setup"}; {"phase": "running", "child_pid": N} once bwrap reports the
agent started; {"phase": "done", "outcome": OUTCOME, "exit_code": N or null, "reason":
"..."}, OUTCOME one of exited (the agent's own exit code), timed_out, setup_failed (the
agent never started), sandbox_failed (this process failed while the agent ran; the agent
is killed first), stopped (by a signal, step 2) and copy_back_failed. `outcome` reads it and prints the class the
run acts on (classify). Its exit code is the agent's when it exited, else 1; run_agent
and sandbox_ok (_run_lib.sh, _sandbox.sh) decide from the record, and selftest.sh drives
run_agent with records whose exit codes say otherwise. It runs under the runner's `python3`
(RUNNER-SETUP.md 'Agent sandbox').
"""

import ctypes
import fcntl
import json
import os
import select
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time

# `python3 -I` puts no script directory on the path; the relay is this one's sibling.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _sandbox_net

# prctl(2)
PR_SET_PDEATHSIG = 1
# Files the agent's filesystem holds at most, whatever their size.
INODES = 1 << 16
# Its exit code when the agent did not exit on its own (the outcome record says why).
FAILED = 1
# The oldest Python this runs on (str.removeprefix).
PYTHON = (3, 9)
USAGE = (
    "usage: _sandbox_run.py <parent pid> <status file> <seconds> <memory> <tasks> "
    "<fs bytes> <own dir> <exits JSON> -- <bwrap argv...>\n"
    "       _sandbox_run.py outcome <status file>\n"
    "       _sandbox_run.py tether <parent pid> <started file> -- <command...>"
)
# What each bound is called where it is set.
BOUNDS = (
    "ATOM_AGENT_TIMEOUT",
    "ATOM_SANDBOX_MEMORY",
    "ATOM_SANDBOX_TASKS",
    "ATOM_SANDBOX_FS",
)
# Where in the agent's filesystem the sandbox's /etc/hosts is written.
NET, HOSTS = "net", "hosts"
# unshare(2), netdevice(7): a new network namespace; an interface's flags, as struct
# ifreq holds them (its name, then the flags in its union); the up flag.
CLONE_NEWNET = 0x40000000
SIOCGIFFLAGS, SIOCSIFFLAGS, IFF_UP = 0x8913, 0x8914, 0x1
IFREQ = "16sH22s"
# Its cgroup's own files that bound it, swap included (systemd-run -p MemorySwapMax=0).
LIMITS = ("memory.max", "memory.swap.max", "pids.max")
# 1 when an OOM kill in the cgroup kills all of it (systemd-run -p OOMPolicy=kill): this
# process goes with it, and its record is left at `running` (classify: killed).
OOM_GROUP = "memory.oom.group"


class SandboxError(Exception):
    """The sandbox cannot be bounded or set up; the message says why."""


class Stopped(Exception):
    """A signal stopped this process (step 2); the message names it."""


def stop(signum, _frame):
    raise Stopped(signal.Signals(signum).name)


def write_status(path, record):
    """`record` as the whole of the outcome record at `path`: a reader sees the old one
    or this one, never part of either."""
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(record, fh)
    os.replace(tmp, path)


def classify(path):
    """The class of what the outcome record at `path` says happened: `agent:<code>`
    (the agent exited with that code), `timeout`, `killed` (the run stopped it: a
    signal this process recorded, or a kill before it could say how the agent ended --
    the cgroup's OOM kill, the run killing its scope) or `setup` (anything else: no
    record, an unreadable one, the agent never started, this process failed while it
    ran, or its directory not copied back)."""
    try:
        with open(path, encoding="utf-8") as fh:
            record = json.load(fh)
    except (OSError, ValueError):
        return "setup"
    if not isinstance(record, dict):
        return "setup"
    if record.get("phase") == "running":
        return "killed"
    if record.get("phase") != "done":
        return "setup"
    code = record.get("exit_code")
    if record.get("outcome") == "exited" and type(code) is int:
        return f"agent:{code}"
    if record.get("outcome") == "timed_out":
        return "timeout"
    if record.get("outcome") == "stopped":
        return "killed"
    return "setup"


def read_text(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def unbounded(memory, tasks, read=read_text):
    """Why this process is not bounded to `memory` bytes and `tasks` tasks, or ''. Only
    cgroup v2 says it: /proc/self/cgroup is then the one line `0::<path>`, and the
    limits are that cgroup's own files under /sys/fs/cgroup (cgroups(7))."""
    try:
        lines = read("/proc/self/cgroup").splitlines()
        if len(lines) != 1 or not lines[0].startswith("0::/") or lines[0] == "0::/":
            first = lines[0] if lines else ""
            return (
                "not in a cgroup v2 scope of its own (/proc/self/cgroup: "
                f"{len(lines)} line(s), the first {first!r})"
            )
        root = "/sys/fs/cgroup" + lines[0].removeprefix("0::")
        got = {name: read(f"{root}/{name}").strip() for name in LIMITS}
        group = read(f"{root}/{OOM_GROUP}").strip()
    except OSError as exc:
        return f"its cgroup's limits cannot be read: {exc.strerror}: {exc.filename}"
    want = dict(zip(LIMITS, (memory, 0, tasks)))
    bad = [
        f"{name} is {got[name]}, not at most {want[name]}"
        for name in LIMITS
        if not got[name].isdigit() or int(got[name]) > want[name]
    ]
    if group != "1":
        bad.append(f"{OOM_GROUP} is {group}, not 1 (OOMPolicy=kill)")
    return "; ".join(bad)


def die_with_parent():
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0) != 0:
        raise SandboxError(f"prctl: {os.strerror(ctypes.get_errno())}")


def run(*argv):
    proc = subprocess.run(argv, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise SandboxError(f"{' '.join(argv)}: {proc.stderr.strip()}")


def empty(path):
    """Remove everything in `path`, following no link."""
    for entry in os.scandir(path):
        if entry.is_dir(follow_symlinks=False):
            shutil.rmtree(entry.path)
        else:
            os.unlink(entry.path)


def mount_fs(own, size):
    """The agent's filesystem: a tmpfs at <own>.fs holding tmp, home and a copy of own,
    the copy bound over own. Returns the tmpfs's path."""
    fs = f"{own}.fs"
    os.makedirs(fs, exist_ok=True)
    run(
        "mount",
        "-t",
        "tmpfs",
        "-o",
        f"size={size},nr_inodes={INODES},mode=0700",
        "tmpfs",
        fs,
    )
    for name in ("tmp", "home", "own"):
        os.mkdir(os.path.join(fs, name), 0o700)
    run("cp", "-a", "--", f"{own}/.", os.path.join(fs, "own"))
    run("mount", "--bind", os.path.join(fs, "own"), own)
    return fs


def exits_net(fs, exits):
    """Step 4: <fs>/net/hosts, this thread's own network namespace, and each exit's
    listeners in it, relayed to that exit; the listeners (stop them)."""
    addrs = _sandbox_net.addresses(exits)  # an exit no name can serve: refused now
    net = os.path.join(fs, NET)
    os.mkdir(net, 0o755)
    with open(os.path.join(net, HOSTS), "w", encoding="utf-8") as fh:
        fh.write(_sandbox_net.hosts(exits))
    # Their threads stay on the host's network.
    dialers = [_sandbox_net.Dialer(host, port) for host, port in exits]
    own_network()
    listeners = []
    try:
        for (host, port), dialer in zip(exits, dialers):
            bound = _sandbox_net.listen(addrs[host], port)
            if not bound:
                raise SandboxError(
                    f"no listener for the exit {host}:{port} at "
                    f"{', '.join(addrs[host])}: the sandbox would have no way to it"
                )
            listeners += bound
            for listener in bound:
                threading.Thread(
                    target=_sandbox_net.relay, args=(listener, dialer.put), daemon=True
                ).start()
    except BaseException:
        for listener in listeners:
            _sandbox_net.stop(listener)
        raise
    return listeners


def own_network():
    """Step 4's namespace: a network namespace of this thread's own, which bwrap, and
    so the sandbox, shares (--share-net). A namespace is a thread's: a thread started
    before, each exit's Dialer's, stays on the host's network and is that exit's way
    out. Its
    loopback is brought up. This process is root in the user namespace that owns the
    new one, so it binds any port there, 443 included; bwrap keeps no capability in
    the sandbox."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.unshare(CLONE_NEWNET) != 0:
        raise SandboxError(f"unshare(CLONE_NEWNET): {os.strerror(ctypes.get_errno())}")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        got = fcntl.ioctl(sock, SIOCGIFFLAGS, struct.pack(IFREQ, b"lo", 0, b""))
        flags = struct.unpack(IFREQ, got)[1]
        fcntl.ioctl(sock, SIOCSIFFLAGS, struct.pack(IFREQ, b"lo", flags | IFF_UP, b""))


def copy_back(fs, own):
    """What the agent left in its directory, into the host's, once bwrap has exited."""
    run("umount", own)
    empty(own)
    run("cp", "-a", "--", os.path.join(fs, "own", "."), own)
    run("umount", fs)
    os.rmdir(fs)


def count(value, name):
    """`value` as a positive int; SandboxError naming `name` otherwise."""
    try:
        n = int(value)
    except ValueError:
        n = 0
    if n < 1:
        raise SandboxError(f"{name} is {value!r}, not a positive number")
    return n


def first_record(status, deadline):
    """bwrap's first --json-status-fd record (a JSON line), or None when bwrap ends its
    output or the deadline passes first."""
    left = deadline - time.monotonic()
    if left <= 0 or not select.select([status], [], [], left)[0]:
        return None
    line = status.readline()
    return json.loads(line) if line else None


def end(proc, child):
    """Kill the sandbox: its pid 1 when bwrap named it (the kernel then kills the rest,
    and bwrap returns once the namespace is empty), else bwrap itself."""
    try:
        if child is None:
            proc.kill()
        else:
            os.kill(child, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def launch(bwrap, secs, sandbox, started):
    """Run bwrap for at most `secs` seconds; (outcome, exit code, reason). `started(pid)`
    is called once bwrap says the agent's namespace started, and sandbox["started"] set.
    """
    deadline = time.monotonic() + secs
    r, w = os.pipe()
    try:
        proc = subprocess.Popen(
            [bwrap[0], "--json-status-fd", str(w), *bwrap[1:]], pass_fds=(w,)
        )
    finally:
        os.close(w)
    child = None
    with os.fdopen(r, encoding="utf-8") as status:
        try:
            first = first_record(status, deadline)
            if first is None or "child-pid" not in first:
                end(proc, None)
                return (
                    "setup_failed",
                    None,
                    f"bwrap exited {proc.returncode} before the agent started",
                )
            child = first["child-pid"]
            sandbox["started"] = True
            started(child)
            try:
                proc.wait(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                end(proc, child)
                return "timed_out", None, f"still running after its {secs}s limit"
            codes = [
                rec["exit-code"]
                for rec in map(json.loads, status)
                if "exit-code" in rec
            ]
        except BaseException:
            if proc.returncode is None:
                end(proc, child)
            raise
    if not codes:
        return (
            "setup_failed",
            None,
            f"bwrap exited {proc.returncode} before the agent ran",
        )
    return "exited", codes[0], ""


def read_exits(text):
    """The exits argument, JSON, as _sandbox_net.checked takes it; SandboxError when it
    is no JSON."""
    try:
        given = json.loads(text)
    except ValueError as exc:
        raise SandboxError(f"the exits {text!r} are not JSON: {exc}") from exc
    return _sandbox_net.checked(given)


def sandbox_up(bounds, own, exits, bwrap, sandbox, status):
    """Steps 1 and 3-6; the agent's outcome. What it set up is in `sandbox` for main to undo."""
    secs, memory, tasks, size = (count(v, n) for v, n in zip(bounds, BOUNDS))
    exits = read_exits(exits)
    why = unbounded(memory, tasks)
    if why:
        raise SandboxError(
            f"the agent's cgroup does not bound it ({why}); the runner needs cgroup "
            "v2 and a systemd user manager with the memory and pids controllers "
            "delegated (RUNNER-SETUP.md 'Agent sandbox')"
        )
    sandbox["fs"] = mount_fs(own, size)
    sandbox["listeners"] = exits_net(sandbox["fs"], exits)

    def running(child):
        write_status(status, {"phase": "running", "child_pid": child})

    return launch(bwrap, secs, sandbox, running)


def undo(sandbox, own):
    """Stop the relay; copy back what the agent left, when it started."""
    for listener in sandbox.get("listeners", ()):
        _sandbox_net.stop(listener)
    if sandbox.get("started"):
        copy_back(sandbox["fs"], own)


def tether(parent, started, argv):
    """Run argv as a process that dies with `parent`, this process's parent: it is
    SIGKILLed when that one dies (PR_SET_PDEATHSIG, kept across the exec), and nothing
    is run when it is already gone (its parent is then not `parent`). Once it will run,
    and only then, the file `started` is made: a run's work (_run.sh) runs this way
    under the process that holds the run, and that file, at a path only _run.sh and
    this process know, is what says the run started -- the work runs -- however the
    run then ends."""
    die_with_parent()
    if os.getppid() != count(parent, "its parent's pid"):
        raise SandboxError(
            f"its parent {parent} ended before it could die with it (its parent is "
            f"now {os.getppid()})"
        )
    try:
        with open(started, "x", encoding="utf-8"):
            pass
    except OSError as exc:
        raise SandboxError(f"{started}: {exc.strerror}") from exc
    os.execvp(argv[0], argv)


def main(argv):
    if len(argv) == 2 and argv[0] == "outcome":
        print(classify(argv[1]))
        return 0
    if len(argv) > 4 and argv[0] == "tether" and argv[3] == "--":
        try:
            tether(argv[1], argv[2], argv[4:])
        except SandboxError as exc:
            print(f"tether: {exc}", file=sys.stderr)
        return FAILED
    # Step 0, before anything else: from here on, its parent's death is its own.
    try:
        die_with_parent()
    except SandboxError as exc:
        print(f"sandbox: {exc}", file=sys.stderr)
        return FAILED
    if sys.version_info < PYTHON:
        print(
            f"sandbox: Python {sys.version.split()[0]} runs this; it needs "
            f"{'.'.join(map(str, PYTHON))} or later (RUNNER-SETUP.md 'Agent sandbox')",
            file=sys.stderr,
        )
        return FAILED
    if len(argv) < 10 or argv[8] != "--":
        print(USAGE, file=sys.stderr)
        return FAILED
    parent, status, own, exits = argv[0], argv[1], argv[6], argv[7]
    bwrap = argv[9:]
    write_status(status, {"phase": "setup"})
    # Until the agent's outcome is known, what ends main is the sandbox's own failure: a
    # refusal it states, or an exception, whose traceback follows in the log. Before the
    # agent started it is the setup's; after, a failure of this process's own.
    done = {
        "phase": "done",
        "outcome": "setup_failed",
        "exit_code": None,
        "reason": "an exception; its traceback follows",
    }
    sandbox, finished, undone = {}, False, False
    handlers = {
        sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        if os.getppid() != count(parent, "its parent's pid"):
            raise SandboxError(
                f"its parent {parent} ended before it could die with it (its parent is "
                f"now {os.getppid()}): no agent starts that nothing would end"
            )
        how = sandbox_up(argv[2:6], own, exits, bwrap, sandbox, status)
        done.update(zip(("outcome", "exit_code", "reason"), how))
        finished = True
    except (SandboxError, _sandbox_net.NetError) as exc:
        done["reason"] = f"{type(exc).__name__}: {exc}"
    except Stopped as exc:
        done.update(outcome="stopped", reason=f"stopped by {exc}")
    finally:
        # A second signal does not cut the undo short.
        for sig in handlers:
            signal.signal(sig, signal.SIG_IGN)
        if not finished and sandbox.get("started") and done["outcome"] != "stopped":
            done["outcome"] = "sandbox_failed"
        try:
            undo(sandbox, own)
            undone = True
        finally:
            if not undone:
                done.update(
                    outcome="copy_back_failed",
                    exit_code=None,
                    reason="the agent's directory was not copied back; the traceback follows",
                )
            write_status(status, done)
            if done["outcome"] != "exited":
                print(f"sandbox: {done['outcome']}: {done['reason']}", file=sys.stderr)
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
    return done["exit_code"] if done["outcome"] == "exited" else FAILED


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
