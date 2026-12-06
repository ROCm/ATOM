# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The part of an agent's sandbox between its cgroup and bwrap (_sandbox.sh).

    python3 -I _sandbox_run.py <memory> <tasks> <fs bytes> <own dir> <model host> \
        <model port> -- <bwrap argv...>

(`-` `-` for no model endpoint). It runs in the agent's own systemd scope (memory.max <memory> bytes, pids.max <tasks>)
and in a user and mount namespace of its own (unshare -Urm), and:

1. refuses to go on unless the kernel says this process is in a cgroup v2 cgroup of its
   own whose memory.max and pids.max are at most what was asked, memory.swap.max 0
   (no swap past memory.max) and memory.oom.group 1 (an OOM kill takes all of it, so
   the sandbox exits 137): on cgroup v1, or where
   the user's systemd was not delegated those controllers, systemd-run starts the scope
   and enforces nothing, so a sandbox there would be unbounded;
2. dies with its parent (PR_SET_PDEATHSIG), as bwrap does with it (--die-with-parent);
3. mounts one tmpfs of <fs bytes> at <own dir>.fs, private to its mount namespace, with
   the sandbox's /tmp, its $HOME and its own directory in it: everything an agent can
   write is in that one bounded filesystem, its pages charged to the scope's memory;
4. copies <own dir> in, binds the copy over <own dir>, runs bwrap, and after bwrap has
   exited copies what the agent left there back into <own dir>, emptied first. The copy
   is `cp -a` from a tree no process writes any more into an empty directory, so a link
   the agent made is copied as a link and nothing is written through one. No process
   of the sandbox outlives bwrap: they are all in its pid namespace, and the kernel
   kills every one of them, and reaps them, before the namespace's pid 1 is gone; and
   none of them ever had the host's <own dir> in reach, only the copy;
5. with a model endpoint (a sandbox with no network of its own, _sandbox.sh SBX_MODEL),
   writes into <own dir>.fs/net the sandbox's /etc/hosts and the bridge it starts in
   (_sandbox_net.py), and relays the unix socket it listens on there to that endpoint
   and nowhere else, for as long as bwrap runs.

Its exit code is bwrap's; anything that fails before bwrap runs (a Python older than
3.9 and a wrong command line included), or the copy back, is 125, with the reason on
stderr. It runs under the runner's `python3` (RUNNER-SETUP.md 'Agent sandbox').
"""

import ctypes
import fcntl
import os
import shutil
import signal
import socket
import struct
import subprocess
import sys

# `python3 -I` puts no script directory on the path; the relay is this one's sibling.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _sandbox_net

# prctl(2)
PR_SET_PDEATHSIG = 1
# Files the agent's filesystem holds at most, whatever their size.
INODES = 1 << 16
SETUP_FAILED = 125
# The oldest Python this runs on (str.removeprefix); an older one is refused with 125.
PYTHON = (3, 9)
USAGE = (
    "usage: _sandbox_run.py <memory> <tasks> <fs bytes> <own dir> <model host|-> "
    "<model port|-> -- <bwrap argv...>"
)
# Where in the agent's filesystem the model relay lives: the socket, the bridge, hosts.
NET, SOCKET, BRIDGE, HOSTS = "net", "model.sock", "bridge.py", "hosts"
# unshare(2), netdevice(7): a new network namespace; an interface's flags, as struct
# ifreq holds them (its name, then the flags in its union); the up flag.
CLONE_NEWNET = 0x40000000
SIOCGIFFLAGS, SIOCSIFFLAGS, IFF_UP = 0x8913, 0x8914, 0x1
IFREQ = "16sH22s"
# Below this port a bind needs a capability; per network namespace (ip-sysctl).
UNPRIVILEGED_PORTS = "/proc/sys/net/ipv4/ip_unprivileged_port_start"
# Its cgroup's own files that bound it, swap included (systemd-run -p MemorySwapMax=0).
LIMITS = ("memory.max", "memory.swap.max", "pids.max")
# 1 when an OOM kill in the cgroup kills all of it (systemd-run -p OOMPolicy=kill): the
# run then sees the sandbox killed (137), never a clean stop that reads as any failure.
OOM_GROUP = "memory.oom.group"


class SandboxError(Exception):
    """The sandbox cannot be bounded or set up; the message says why."""


# What setting it up can raise -- its own refusals, the relay's, the system's, and a
# runtime short of what this code calls -- each a setup failure (125), not a traceback.
SETUP_ERRORS = (
    SandboxError,
    _sandbox_net.NetError,
    OSError,
    ValueError,
    TypeError,
    AttributeError,
    LookupError,
)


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


def model_net(fs, host, port):
    """Step 5: <fs>/net with the sandbox's /etc/hosts and the bridge, and the relay of
    its socket to host:port; the relay's listening socket (closed before the copy back,
    whose unmount it would hold)."""
    _sandbox_net.listen_at(host)  # an endpoint the bridge cannot serve: refused now
    net = os.path.join(fs, NET)
    os.mkdir(net, 0o755)
    with open(os.path.join(net, HOSTS), "w", encoding="utf-8") as fh:
        fh.write(_sandbox_net.hosts(host))
    shutil.copyfile(_sandbox_net.__file__, os.path.join(net, BRIDGE))
    return _sandbox_net.forward(net, SOCKET, host, port)


def own_network():
    """Step 5's namespace: a network namespace of this thread's own, which bwrap, and
    so the sandbox, shares (--share-net). A namespace is a thread's: the relay's thread,
    started before, stays on the host's network and is the one way out. Its loopback is
    brought up, and its every port opened to bind (ip_unprivileged_port_start 0, a
    setting of this namespace alone), so the bridge listens on the endpoint's own port,
    443 included, with no capability: bwrap keeps none in the sandbox."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.unshare(CLONE_NEWNET) != 0:
        raise SandboxError(f"unshare(CLONE_NEWNET): {os.strerror(ctypes.get_errno())}")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        got = fcntl.ioctl(sock, SIOCGIFFLAGS, struct.pack(IFREQ, b"lo", 0, b""))
        flags = struct.unpack(IFREQ, got)[1]
        fcntl.ioctl(sock, SIOCSIFFLAGS, struct.pack(IFREQ, b"lo", flags | IFF_UP, b""))
    with open(UNPRIVILEGED_PORTS, "w", encoding="utf-8") as fh:
        fh.write("0")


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
        raise SandboxError(
            f"{name} is {value!r}, not a positive number of bytes or tasks"
        )
    return n


def main(argv):
    if sys.version_info < PYTHON:
        print(
            f"sandbox: Python {sys.version.split()[0]} runs this; it needs "
            f"{'.'.join(map(str, PYTHON))} or later (RUNNER-SETUP.md 'Agent sandbox')",
            file=sys.stderr,
        )
        return SETUP_FAILED
    if len(argv) < 8 or argv[6] != "--":
        print(USAGE, file=sys.stderr)
        return SETUP_FAILED
    own, host, port, bwrap = argv[3], argv[4], argv[5], argv[7:]
    relay = None
    try:
        memory = count(argv[0], "ATOM_SANDBOX_MEMORY")
        tasks = count(argv[1], "ATOM_SANDBOX_TASKS")
        size = count(argv[2], "ATOM_SANDBOX_FS")
        why = unbounded(memory, tasks)
        if why:
            raise SandboxError(
                f"the agent's cgroup does not bound it ({why}); the runner needs cgroup "
                "v2 and a systemd user manager with the memory and pids controllers "
                "delegated (RUNNER-SETUP.md 'Agent sandbox')"
            )
        die_with_parent()
        fs = mount_fs(own, size)
        if host != "-":
            relay = model_net(fs, host, count(port, "the model endpoint's port"))
            own_network()
    except SETUP_ERRORS as exc:
        # What fails before bwrap runs is the sandbox's own setup, the runner's: 125,
        # never a code the run reads as the agent's or the backend's.
        print(f"sandbox: {type(exc).__name__}: {exc}", file=sys.stderr)
        return SETUP_FAILED
    rc = subprocess.run(bwrap, check=False).returncode
    try:
        if relay is not None:
            _sandbox_net.stop(relay)
        copy_back(fs, own)
    except (SandboxError, OSError) as exc:
        print(
            f"sandbox: the agent's directory was not copied back: {exc}",
            file=sys.stderr,
        )
        return SETUP_FAILED
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
