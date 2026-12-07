# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""_sandbox_run, the part of an agent's sandbox between its cgroup and bwrap: its outcome
record (every failure before the agent runs is `setup`, the agent's own exit code is the
agent's whatever it is, a record left at `running` is `killed`), the time limit it
enforces from outside the sandbox, its verdict on the cgroup it runs in (bounded only
on cgroup v2, with the limits it was asked for), that it dies with its parent, the copy
back, and the model endpoint's relay it runs for a replay's sandbox (_sandbox_net). Real
bwrap where a case needs one; the cgroup, the mount and the copy back stubbed, which
a host without cgroup v2 cannot give. The real sandbox -- every bound enforced, no process
outliving it, a replay's network the model alone -- is _bounds_test.sh's,
_panel_test.sh's and _net_test.sh's, on a cgroup v2 runner."""

import contextlib
import errno
import json
import os
import pathlib
import signal
import socket
import struct
import subprocess
import sys
import threading
import time

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _sandbox_net
import _sandbox_run

# prctl(2)
PR_GET_PDEATHSIG = 2
# The least bwrap that runs a command as _sandbox.sh's does: namespaces of its own (its
# own pid namespace and /proc: the command sees no process outside it), the host's tree.
BWRAP = (
    "bwrap",
    "--unshare-all",
    "--share-net",
    "--die-with-parent",
    "--new-session",
    "--dev-bind",
    "/",
    "/",
    "--proc",
    "/proc",
)


def args(
    status,
    cmd,
    *,
    parent=None,
    secs="60",
    bounds=("1024", "64", "1024"),
    exits="[]",
    bwrap=BWRAP,
):
    return [
        str(os.getppid()) if parent is None else parent,
        str(status),
        secs,
        *bounds,
        "/nonexistent",
        exits,
        "--",
        *bwrap,
        "--",
        *cmd,
    ]


@pytest.fixture
def stubbed(monkeypatch, tmp_path):
    """main with the steps a host without cgroup v2 cannot take stubbed -- the cgroup's verdict, the
    tmpfs, the copy back -- and everything else, bwrap included, real."""
    monkeypatch.setattr(_sandbox_run, "unbounded", lambda m, t: "")
    monkeypatch.setattr(_sandbox_run, "die_with_parent", lambda: None)
    monkeypatch.setattr(_sandbox_run, "mount_fs", lambda own, size: str(tmp_path))
    monkeypatch.setattr(_sandbox_run, "copy_back", lambda fs, own: None)
    # The network namespace would be the test process's own (its relay is
    # test_the_relay_reaches_each_exit_and_nothing_else's, in a process of its own).
    monkeypatch.setattr(_sandbox_run, "own_network", lambda: None)
    return tmp_path


def record(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def raises(exc):
    def step(*_):
        raise exc

    return step


def no_ipv6_bind(monkeypatch):
    real = socket.socket.bind

    def bind(sock, address):
        if sock.family == socket.AF_INET6:
            raise OSError(errno.EADDRNOTAVAIL, "no IPv6 here")
        return real(sock, address)

    monkeypatch.setattr(socket.socket, "bind", bind)
    monkeypatch.setattr(_sandbox_run, "own_network", lambda: None)


# Every way the sandbox can fail before its agent starts, each with what it changes in
# the stubbed run: (args' keywords, the attribute set and to what, or a callable that
# patches, the exception main lets out: None for a refusal it states). The agent's
# command would leave a marker; none does.
BEFORE_THE_AGENT = {
    "the time limit is not a positive number": ({"secs": "0"}, None, None),
    "memory is not a number": ({"bounds": ("8x", "64", "1024")}, None, None),
    "tasks are empty": ({"bounds": ("1024", "", "1024")}, None, None),
    "tasks are negative": ({"bounds": ("1024", "-1", "1024")}, None, None),
    "the filesystem is 0 bytes": ({"bounds": ("1024", "64", "0")}, None, None),
    "the cgroup does not bound it": (
        {},
        ("unbounded", lambda m, t: "not in a cgroup v2 scope"),
        None,
    ),
    "its parent is not the shell that launched it (that one is gone)": (
        {"parent": "1"},
        None,
        None,
    ),
    "its parent's pid is not a number": ({"parent": "x"}, None, None),
    "the mount raises": ({}, ("mount_fs", raises(KeyError("fs"))), KeyError),
    "the relay raises": (
        {"exits": '[["localhost", 8000]]'},
        ("exits_net", raises(struct.error("ifreq"))),
        struct.error,
    ),
    "the exits are no JSON": ({"exits": "localhost 8000"}, None, None),
    "an exit's port is not a number": (
        {"exits": '[["localhost", "http"]]'},
        None,
        None,
    ),
    "an exit's port is out of range": ({"exits": '[["localhost", 65536]]'}, None, None),
    "an exit is no pair": ({"exits": '[["localhost"]]'}, None, None),
    "an exit off the loopback": ({"exits": '[["10.1.2.3", 8000]]'}, None, None),
    "no listener can be bound": ({"exits": '[["::1", 8000]]'}, no_ipv6_bind, None),
    "no bwrap": ({"bwrap": ("/nonexistent/bwrap",)}, None, FileNotFoundError),
    "bwrap's own setup fails": (
        {"bwrap": (*BWRAP, "--ro-bind", "/nonexistent", "/x")},
        None,
        None,
    ),
}


@pytest.mark.parametrize("case", sorted(BEFORE_THE_AGENT))
def test_every_failure_before_the_agent_runs_is_setup(
    case, stubbed, monkeypatch, capsys
):
    """Each a `setup` record, whatever it is -- a refusal it states, or any exception,
    whose traceback the log then holds -- and never a code the agent could also exit
    with: nothing is read from an exit code."""
    keywords, patch, raised = BEFORE_THE_AGENT[case]
    if callable(patch):
        patch(monkeypatch)
    elif patch:
        monkeypatch.setattr(_sandbox_run, *patch)
    marker, status = stubbed / "agent-ran", stubbed / "status.json"
    rc = []
    with pytest.raises(raised) if raised else contextlib.nullcontext():
        rc.append(_sandbox_run.main(args(status, ("touch", str(marker)), **keywords)))
    assert rc == ([] if raised else [1])
    assert (_sandbox_run.classify(status), marker.exists()) == ("setup", False)
    assert (
        record(status)["outcome"] == "setup_failed"
        and "sandbox: setup_failed" in capsys.readouterr().err
    )


@pytest.mark.parametrize(
    "argv",
    [
        ["status.json", "60", "1024", "64"],
        # The command line before the time limit was one: no seconds.
        [
            "status.json",
            "1024",
            "64",
            "1024",
            "/nonexistent",
            "-",
            "-",
            "--",
            "bwrap",
            "true",
        ],
    ],
)
def test_a_wrong_command_line_leaves_no_record_which_is_setup(
    argv, stubbed, monkeypatch, capsys
):
    monkeypatch.chdir(stubbed)
    assert _sandbox_run.main(argv) == 1
    assert "usage" in capsys.readouterr().err
    assert (
        not (stubbed / "status.json").exists()
        and _sandbox_run.classify("status.json") == "setup"
    )


def test_a_python_older_than_it_needs_is_setup(stubbed, monkeypatch, capsys):
    """str.removeprefix is 3.9's: an older python3 on the runner is refused and says so,
    before anything runs; the run sees no record, which is setup."""
    newer = sys.version_info[0] + 1
    monkeypatch.setattr(_sandbox_run, "PYTHON", (newer, 0))
    status = stubbed / "status.json"
    assert _sandbox_run.main(args(status, ("true",))) == 1
    assert f"it needs {newer}.0 or later" in capsys.readouterr().err
    assert _sandbox_run.classify(status) == "setup"


@pytest.mark.parametrize(
    "text, want",
    [
        (None, "setup"),  # no record: systemd-run, env, unshare or python3 failed first
        ("", "setup"),
        ("[]", "setup"),
        ('{"phase": "setup"}', "setup"),
        ('{"phase": "running", "child_pid": 7}', "killed"),
        (
            '{"phase": "done", "outcome": "exited", "exit_code": 3, "reason": ""}',
            "agent:3",
        ),
        (
            '{"phase": "done", "outcome": "exited", "exit_code": "3", "reason": ""}',
            "setup",
        ),
        (
            '{"phase": "done", "outcome": "timed_out", "exit_code": null, "reason": ""}',
            "timeout",
        ),
        (
            '{"phase": "done", "outcome": "setup_failed", "exit_code": null, "reason": ""}',
            "setup",
        ),
        (
            '{"phase": "done", "outcome": "stopped", "exit_code": null, "reason": ""}',
            "killed",
        ),
        (
            '{"phase": "done", "outcome": "copy_back_failed", "exit_code": null, "reason": ""}',
            "setup",
        ),
        (
            '{"phase": "done", "outcome": "sandbox_failed", "exit_code": null, "reason": ""}',
            "setup",
        ),
    ],
)
def test_the_class_is_the_records(text, want, tmp_path):
    status = tmp_path / "status.json"
    if text is not None:
        status.write_text(text, encoding="utf-8")
    assert _sandbox_run.classify(status) == want
    got = subprocess.run(
        [sys.executable, "-I", str(HERE / "_sandbox_run.py"), "outcome", str(status)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert got == want + "\n"


@pytest.mark.parametrize("code", [0, 1, 124, 125, 137])
def test_an_agents_exit_code_is_the_agents_whatever_it_is(code, stubbed):
    """124, 125 and 137 included: an agent cannot pass itself off as a timeout, a sandbox
    that failed or a kill by exiting with their old codes."""
    status = stubbed / "status.json"
    rc = _sandbox_run.main(args(status, ("sh", "-c", f"exit {code}")))
    assert (rc, _sandbox_run.classify(status)) == (code, f"agent:{code}")


def test_the_limit_holds_against_an_agent_that_stops_every_process_it_sees(stubbed):
    """The agent SIGSTOPs every process in its namespace and sleeps past its limit. The
    limit is _sandbox_run's, outside the namespace: the agent is killed at it, and no
    process of the sandbox is left when main returns (bwrap returns once its pid
    namespace is empty): the agent's next step, due 2 seconds after the limit, never
    comes."""
    status, late = stubbed / "status.json", stubbed / "late"
    stop = (
        "for p in /proc/[0-9]*; do n=${p#/proc/}; [ $n != $$ ] && kill -STOP $n; done; "
        f"sleep 3; touch {late}"
    )
    t0 = time.monotonic()
    rc = _sandbox_run.main(args(status, ("sh", "-c", stop), secs="1"))
    took = time.monotonic() - t0
    assert (rc, _sandbox_run.classify(status)) == (1, "timeout")
    assert took < 2.5, f"killed {took:.1f}s after a 1s limit"
    time.sleep(3)
    assert not late.exists()


def test_a_failure_of_its_own_while_the_agent_runs_ends_the_agent(stubbed, monkeypatch):
    """Whatever raises after bwrap started (here: the `running` record cannot be
    written) kills the sandbox before main returns: the agent never runs on unwatched.
    """
    real = _sandbox_run.write_status

    def write(path, rec):
        if rec.get("phase") == "running":
            raise OSError(errno.ENOSPC, "No space left on device")
        real(path, rec)

    monkeypatch.setattr(_sandbox_run, "write_status", write)
    status, late = stubbed / "status.json", stubbed / "late"
    t0 = time.monotonic()
    with pytest.raises(OSError):
        _sandbox_run.main(args(status, ("sh", "-c", f"sleep 2; touch {late}")))
    assert time.monotonic() - t0 < 2
    time.sleep(3)  # the agent's next step was due 2 seconds in
    assert not late.exists()
    assert record(status)["outcome"] == "sandbox_failed"
    assert _sandbox_run.classify(status) == "setup"


def test_a_bwrap_that_never_starts_the_agent_is_setup_at_the_limit(stubbed):
    """bwrap hangs before it reports the agent's namespace: the limit still holds, and
    what failed is the setup (no agent ran), not a timeout of the agent's."""
    hang = stubbed / "bwrap"
    hang.write_text("#!/bin/sh\nexec sleep 30\n", encoding="utf-8")
    hang.chmod(0o755)
    status = stubbed / "status.json"
    t0 = time.monotonic()
    rc = _sandbox_run.main(args(status, ("true",), secs="1", bwrap=(str(hang),)))
    assert (rc, _sandbox_run.classify(status)) == (1, "setup")
    assert time.monotonic() - t0 < 5


def test_a_copy_back_that_fails_is_setup(stubbed, monkeypatch):
    monkeypatch.setattr(
        _sandbox_run, "copy_back", raises(_sandbox_run.SandboxError("umount: busy"))
    )
    status = stubbed / "status.json"
    with pytest.raises(_sandbox_run.SandboxError):
        _sandbox_run.main(args(status, ("true",)))
    assert record(status)["outcome"] == "copy_back_failed"
    assert _sandbox_run.classify(status) == "setup"


def test_a_second_signal_does_not_cut_the_undo_short(stubbed, monkeypatch):
    """TERM while the agent runs stops it (step 2); a second TERM while what it left is
    copied back is ignored: the copy finishes and the record says `stopped`."""
    copied = []

    def copy_back(fs, own):
        os.kill(os.getpid(), signal.SIGTERM)
        copied.append(own)

    monkeypatch.setattr(_sandbox_run, "copy_back", copy_back)
    status = stubbed / "status.json"
    first = threading.Timer(1.0, os.kill, (os.getpid(), signal.SIGTERM))
    first.start()
    try:
        rc = _sandbox_run.main(args(status, ("sleep", "30")))
    finally:
        first.cancel()
    assert (rc, copied, record(status)["outcome"]) == (1, ["/nonexistent"], "stopped")
    assert _sandbox_run.classify(status) == "killed"


def test_tether_runs_a_command_that_dies_with_its_parent(tmp_path):
    """`tether <pid> <started> -- cmd` runs cmd when <pid> is its parent, making
    <started> first; when it is not (that parent is gone: nothing would
    end the command with it), or <started> cannot be made, nothing runs and <started>
    says nothing started."""
    script = str(HERE / "_sandbox_run.py")
    ran, refused, unmade = tmp_path / "ran", tmp_path / "refused", tmp_path / "unmade"
    started, gone = tmp_path / "started", tmp_path / "gone"

    def tether(parent, marker, out):
        argv = [sys.executable, "-I", script, "tether", parent, str(marker), "--"]
        argv += ["touch", str(out)]
        return subprocess.run(argv, capture_output=True, text=True, check=False)

    ok = tether(str(os.getpid()), started, ran)
    other = tether("1", gone, refused)
    nodir = tether(str(os.getpid()), tmp_path / "no" / "started", unmade)
    assert (ok.returncode, ran.exists()) == (0, True)
    assert started.exists()
    assert (other.returncode, refused.exists(), gone.exists()) == (1, False, False)
    assert "ended before it could die with it" in other.stderr
    assert (nodir.returncode, unmade.exists()) == (1, False)


def test_its_steps_run_in_order_and_the_record_follows_them(stubbed, monkeypatch):
    order = []
    monkeypatch.setattr(_sandbox_run, "die_with_parent", lambda: order.append("pdeath"))
    monkeypatch.setattr(
        _sandbox_run, "mount_fs", lambda own, size: order.append("fs") or "fs"
    )
    monkeypatch.setattr(_sandbox_run, "copy_back", lambda fs, own: order.append("back"))
    monkeypatch.setattr(
        _sandbox_run, "exits_net", lambda fs, exits: order.append("net") or []
    )
    real = _sandbox_run.write_status
    monkeypatch.setattr(
        _sandbox_run,
        "write_status",
        lambda p, rec: order.append(rec["phase"]) or real(p, rec),
    )
    status = stubbed / "status.json"
    assert _sandbox_run.main(args(status, ("sh", "-c", "exit 7"))) == 7
    # The network before the agent, in every sandbox, a live review's included.
    assert order == ["pdeath", "setup", "fs", "net", "running", "back", "done"]


def test_a_setup_failure_copies_nothing_back(stubbed, monkeypatch):
    """The host's directory is untouched when the agent never started."""
    back = []
    monkeypatch.setattr(_sandbox_run, "copy_back", lambda fs, own: back.append(fs))
    status = stubbed / "status.json"
    with pytest.raises(FileNotFoundError):
        _sandbox_run.main(args(status, ("true",), bwrap=("/nonexistent/bwrap",)))
    assert back == [] and _sandbox_run.classify(status) == "setup"


def test_emptying_follows_no_link(tmp_path):
    """A link to a directory the agent left is removed as a link: what it points at,
    outside the agent's directory, is untouched."""
    own, outside = tmp_path / "own", tmp_path / "outside"
    own.mkdir()
    outside.mkdir()
    (outside / "keep").write_text("x", encoding="utf-8")
    (own / "dirlink").symlink_to(outside, target_is_directory=True)
    (own / "sub").mkdir()
    (own / "sub" / "f").write_text("x", encoding="utf-8")
    _sandbox_run.empty(str(own))
    assert list(own.iterdir()) == []
    assert (outside / "keep").read_text(encoding="utf-8") == "x"


def test_a_parent_death_signal_it_cannot_set_starts_nothing(
    stubbed, monkeypatch, capsys
):
    """Step 0 comes before any record: a prctl that fails leaves none, which is setup."""
    monkeypatch.setattr(
        _sandbox_run,
        "die_with_parent",
        raises(_sandbox_run.SandboxError("prctl: Operation not permitted")),
    )
    marker, status = stubbed / "agent-ran", stubbed / "status.json"
    assert _sandbox_run.main(args(status, ("touch", str(marker)))) == 1
    assert "prctl" in capsys.readouterr().err
    assert (status.exists(), marker.exists()) == (False, False)
    assert _sandbox_run.classify(status) == "setup"


# _sandbox_run.py in a process of its own, with the steps a host without cgroup v2 cannot take stubbed
# as `stubbed` does; its parent's pid is its last argument, put first.
DRIVER = (
    "import sys; sys.path.insert(0, sys.argv[1]); import _sandbox_run as s; "
    "s.unbounded = lambda m, t: ''; s.mount_fs = lambda own, size: sys.argv[2]; "
    "s.copy_back = lambda fs, own: None; s.own_network = lambda: None; a = sys.argv[3:]; "
    "sys.exit(s.main([a[-1], *a[:-1]]))"
)


def driven(tmp_path, cmd, parent):
    """The driver's argv: `cmd` the agent, `parent` (None: added by the caller) last."""
    rest = args(tmp_path / "status.json", cmd, parent="")[1:]
    tail = [] if parent is None else [parent]
    return [sys.executable, "-c", DRIVER, str(HERE), str(tmp_path), *rest, *tail]


@contextlib.contextmanager
def own_group(argv):
    """`argv` in a session and process group of its own, every process of which is
    SIGKILLed when the test ends, however it ends: no sandbox this test starts outlives
    it."""
    proc = subprocess.Popen(argv, start_new_session=True)
    try:
        yield proc
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def phase_within(status, phases, secs):
    """The record's phase once it is one of `phases`, or the last seen at `secs`."""
    deadline, phase = time.monotonic() + secs, None
    while time.monotonic() < deadline:
        with contextlib.suppress(OSError, ValueError):
            phase = record(status)["phase"]
        if phase in phases:
            break
        time.sleep(0.05)
    return phase


def test_a_parent_gone_before_it_could_die_with_it_starts_no_agent(tmp_path):
    """The race: the shell that launches it exits at once. Whether it is gone before
    the parent-death signal is set (its parent is then not the one named: refused) or
    after (the signal kills it), no agent runs, unwatched, on a parent nobody has."""
    marker = tmp_path / "agent-ran"
    argv = driven(tmp_path, ("sh", "-c", f"sleep 1; touch {marker}"), None)
    status = tmp_path / "status.json"
    with own_group(["sh", "-c", '"$0" "$@" "$$" & exit 0', *argv]):
        phase_within(status, ("done",), 5)
        time.sleep(1.5)  # the agent's touch was due 1 second after it started
    assert not marker.exists()
    assert _sandbox_run.classify(status) == "setup"


def test_a_ctrl_c_to_its_process_group_is_a_kill_not_a_setup_failure(tmp_path):
    """SIGINT reaches every process of the group (a Ctrl-C), bwrap and this one alike:
    the run was stopped (`killed`, flow), which is no sandbox failure (`setup`, env), and
    the agent is ended with it."""
    marker, status = tmp_path / "agent-ran", tmp_path / "status.json"
    argv = driven(tmp_path, ("sh", "-c", f"sleep 1; touch {marker}"), str(os.getpid()))
    with own_group(argv) as proc:
        assert phase_within(status, ("running",), 10) == "running"
        os.killpg(proc.pid, signal.SIGINT)
        proc.wait(timeout=10)
        time.sleep(1.5)
    assert record(status)["outcome"] == "stopped"
    assert _sandbox_run.classify(status) == "killed"
    assert not marker.exists()


def test_die_with_parent_sets_sigkill_as_the_parent_death_signal():
    """In a child of its own, so this test's process keeps its own setting."""
    code = (
        "import ctypes, sys; sys.path.insert(0, sys.argv[1]); import _sandbox_run; "
        "_sandbox_run.die_with_parent(); libc = ctypes.CDLL(None); "
        "sig = ctypes.c_int(); libc.prctl(int(sys.argv[2]), ctypes.byref(sig), 0, 0, 0); "
        "sys.exit(sig.value)"
    )
    argv = [sys.executable, "-c", code, str(HERE), str(PR_GET_PDEATHSIG)]
    rc = subprocess.run(argv, check=False).returncode
    assert rc == signal.SIGKILL


def test_the_copy_back_leaves_exactly_what_the_agent_left(monkeypatch, tmp_path):
    """The host directory is emptied, then filled from the agent's copy: what the
    agent deleted is gone, what it wrote is there, its link is a link."""
    own, fs = tmp_path / "own", tmp_path / "own.fs"
    (own / "sub").mkdir(parents=True)
    (own / "old.txt").write_text("deleted by the agent", encoding="utf-8")
    (own / "sub" / "stale").write_text("x", encoding="utf-8")
    (fs / "own").mkdir(parents=True)
    (fs / "own" / "new.txt").write_text("written", encoding="utf-8")
    (fs / "own" / "link").symlink_to("/etc/passwd")

    def run(*argv):
        if argv[0] == "umount" and argv[1] == str(fs):
            _sandbox_run.empty(fs)  # what unmounting the tmpfs leaves of it
        elif argv[0] != "umount":
            subprocess.run(argv, check=True)

    monkeypatch.setattr(_sandbox_run, "run", run)
    _sandbox_run.copy_back(str(fs), str(own))
    assert sorted(p.name for p in own.iterdir()) == ["link", "new.txt"]
    assert (own / "link").is_symlink() and not fs.exists()


# _sandbox_run: the cgroup v2 limits a sandbox runs under, read back from the kernel.
SCOPE = "/user.slice/user-1.slice/user@1.service/app.slice/run-x.scope"


def kernel(files):
    """A read(path) answering from `files`, as the kernel would; a missing one raises."""

    def read(path):
        if path not in files:
            raise FileNotFoundError(errno.ENOENT, "No such file", path)
        return files[path]

    return read


def v2(
    memory="1073741824\n",
    tasks="512\n",
    cgroup=f"0::{SCOPE}\n",
    swap="0\n",
    group="1\n",
):
    root = f"/sys/fs/cgroup{SCOPE}"
    files = {
        "/proc/self/cgroup": cgroup,
        f"{root}/memory.max": memory,
        f"{root}/memory.swap.max": swap,
        f"{root}/pids.max": tasks,
        f"{root}/memory.oom.group": group,
    }
    return {k: v for k, v in files.items() if v is not None}


def test_a_v2_scope_with_its_limits_is_bounded():
    assert _sandbox_run.unbounded(1 << 30, 512, kernel(v2())) == ""


@pytest.mark.parametrize(
    "files, why",
    [
        # cgroup v1 (or hybrid): the scope is in the name=systemd tree, memory is not.
        (
            v2(cgroup=f"12:memory:/user.slice\n1:name=systemd:{SCOPE}\n"),
            "not in a cgroup v2 scope",
        ),
        (v2(cgroup="0::/\n"), "not in a cgroup v2 scope"),
        # hybrid: a unified line beside the v1 controllers, which still hold memory
        (
            v2(cgroup=f"0::{SCOPE}\n4:memory:/user.slice\n1:name=systemd:{SCOPE}\n"),
            "not in a cgroup v2 scope",
        ),
        (v2(memory="max\n"), "memory.max"),
        (v2(memory="2147483648\n"), "memory.max"),
        (v2(tasks="max\n"), "pids.max"),
        (v2(swap="max\n"), "memory.swap.max"),
        (v2(swap="1048576\n"), "memory.swap.max"),
        (v2(swap=None), "No such file"),
        # An OOM kill that does not take the whole scope (OOMPolicy is not kill).
        (v2(group="0\n"), "memory.oom.group is 0, not 1"),
        (v2(group=None), "No such file"),
        ({"/proc/self/cgroup": f"0::{SCOPE}\n"}, "No such file"),
        ({}, "No such file"),
    ],
)
def test_anything_short_of_every_limit_is_unbounded(files, why):
    assert why in _sandbox_run.unbounded(1 << 30, 512, kernel(files))


# _sandbox_net: the one way out of a replay's sandbox, the model endpoint. The real
# namespace -- github.com unreachable, the model answering -- is _net_test.sh's.


@pytest.mark.parametrize(
    "url, want",
    [
        ("http://localhost:30000", ("localhost", 30000)),
        ("https://gw.example.com/v1", ("gw.example.com", 443)),
        ("http://127.0.0.1", ("127.0.0.1", 80)),
    ],
)
def test_the_endpoint_is_the_urls_host_and_port(url, want):
    assert _sandbox_net.endpoint(url) == want


@pytest.mark.parametrize(
    "url", ["", "localhost:30000", "ftp://x/", "ftp://x:21/", "http://:80/"]
)
def test_a_url_naming_no_http_host_is_no_endpoint(url):
    with pytest.raises(_sandbox_net.NetError):
        _sandbox_net.endpoint(url)


def test_an_address_off_the_loopback_cannot_be_pointed_at_it():
    """A name can be pointed at the sandbox's loopback (its /etc/hosts); an address
    other than a loopback one cannot, and is refused before anything runs."""
    assert _sandbox_net.addresses([("127.0.0.1", 80)]) == {"127.0.0.1": ("127.0.0.1",)}
    with pytest.raises(_sandbox_net.NetError):
        _sandbox_net.addresses([("10.1.2.3", 80)])
    with pytest.raises(_sandbox_net.NetError):
        _sandbox_net.exits("live", "http://10.1.2.3:8000")


def test_each_exit_name_has_a_loopback_address_of_its_own():
    """Two names on one port (a model endpoint at 443 beside api.github.com:443) each
    get an address of their own, none an exit's literal address nor localhost's; the
    hosts file, the sandbox's only resolver, names localhost and those names alone."""
    given = [("gw.example.com", 443), ("127.0.0.2", 80), ("api.github.com", 443)]
    got = _sandbox_net.addresses(given)
    assert got == {
        "gw.example.com": ("127.0.0.3",),
        "127.0.0.2": ("127.0.0.2",),
        "api.github.com": ("127.0.0.4",),
    }
    assert _sandbox_net.hosts(given) == (
        "127.0.0.1 localhost\n::1 localhost\n"
        "127.0.0.3 gw.example.com\n127.0.0.4 api.github.com\n"
    )
    assert _sandbox_net.addresses([("localhost", 30000)]) == {
        "localhost": _sandbox_net.LOOPBACK
    }


@pytest.mark.parametrize(
    "mode, want",
    [
        ("replay", [["localhost", 30000]]),
        ("live", [["localhost", 30000], ["api.github.com", 443]]),
    ],
)
def test_a_live_review_adds_githubs_api_and_a_replay_nothing(mode, want):
    """The exits are the model endpoint, and live api.github.com:443 alone: no other
    GitHub host (the storage hosts its API redirects artifacts and logs to are fetched
    by the runner, _ci.py)."""
    assert _sandbox_net.exits(mode, "http://localhost:30000") == want
    with pytest.raises(_sandbox_net.NetError):
        _sandbox_net.exits("share", "http://localhost:30000")


@pytest.mark.parametrize(
    "mode, url, want",
    [
        ("replay", "", [["api.anthropic.com", 443]]),
        ("live", "", [["api.anthropic.com", 443], ["api.github.com", 443]]),
        ("replay", "https://gw.example:8443/v1", [["gw.example", 8443]]),
        ("live", "https://gw.example", [["gw.example", 443], ["api.github.com", 443]]),
    ],
)
def test_the_model_exit_is_claude_codes_default_unset_and_follows_the_url_set(
    mode, url, want
):
    """ANTHROPIC_BASE_URL unset (empty, as _sandbox.sh passes it): the agent talks to
    Claude Code's default endpoint, so that is the model exit; set, the exit follows it.
    Through the shell as run_panel and preflight.sh call it, too."""
    assert _sandbox_net.exits(mode, url) == want
    proc = subprocess.run(
        [
            "bash",
            "-c",
            f'. "{HERE}/_sandbox.sh"; sandbox_exits {mode}; echo "$SBX_EXITS"',
        ],
        capture_output=True,
        text=True,
        env={"PATH": os.environ["PATH"], "ANTHROPIC_BASE_URL": url},
        check=True,
    )
    assert json.loads(proc.stdout) == want


@pytest.mark.parametrize(
    "given",
    [{}, [["h"]], [["h", "1"]], [["", 1]], [["h", 0]], [["h", 1 << 16]], [["h", True]]],
)
def test_exits_that_are_not_host_port_pairs_are_refused(given):
    with pytest.raises(_sandbox_net.NetError):
        _sandbox_net.checked(given)


def in_own_user_namespace(code, *argv):
    """`code` run by a python of its own in a user namespace of its own (`unshare -Ur`,
    as _sandbox_run.py runs), so a network namespace it makes is no capability of the
    host's; its stdout as JSON."""
    run = [
        "unshare",
        "--user",
        "--map-root-user",
        sys.executable,
        "-I",
        "-c",
        code,
        str(HERE),
        *argv,
    ]
    return json.loads(
        subprocess.run(
            run, capture_output=True, text=True, check=True, timeout=60
        ).stdout
    )


RELAY = r"""
import json, os, socket, sys, threading
sys.path.insert(0, sys.argv[1])
import _sandbox_run
def server(answer):
    srv = socket.create_server(("127.0.0.1", 0))
    def serve():
        while True:
            conn, _ = srv.accept()
            with conn:
                conn.sendall(answer + conn.recv(100))
    threading.Thread(target=serve, daemon=True).start()
    return srv.getsockname()[1]
model, second, other = server(b"model:"), server(b"second:"), server(b"other:")
# Two exits: the model at localhost, and a second host name relayed to the host's
# loopback (as api.github.com is relayed to GitHub), an address of its own inside.
exits = [("localhost", model), ("second.example", second)]
real = _sandbox_run._sandbox_net.Dialer
_sandbox_run._sandbox_net.Dialer = lambda host, port: real("127.0.0.1", port)
listeners = _sandbox_run.exits_net(sys.argv[2], exits)
named = _sandbox_run._sandbox_net.addresses(exits)["second.example"][0]
def ask(addr, port):
    try:
        with socket.create_connection((addr, port), timeout=5) as c:
            c.sendall(b"ping")
            return c.recv(100).decode()
    except OSError as exc:
        return type(exc).__name__
def abstract(name):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        s.connect("\0" + name)
        return "connected"
    except OSError as exc:
        return type(exc).__name__
low = _sandbox_run._sandbox_net.listen(("127.0.0.1",), 443)
print(json.dumps({
    "model": ask("127.0.0.1", model),
    "second": ask(named, second),
    "second_at_localhost": ask("127.0.0.1", second),
    "other": ask("127.0.0.1", other),
    "abstract": abstract(sys.argv[3]),
    "ifs": [n for _, n in socket.if_nameindex()],
    "hosts": open(os.path.join(sys.argv[2], "net", "hosts")).read(),
    "listening": sorted(s.getsockname()[0] for s in listeners),
    "low": low[0].getsockname()[1],
}))
"""


def test_the_relay_reaches_each_exit_and_nothing_else(tmp_path):
    """From the main thread once in its own network namespace -- where bwrap runs the
    sandbox -- each exit's port answers as that exit, at its own name's address
    (relayed by a thread still on the host's network); another service on the host's
    loopback, and an abstract UNIX socket the host listens on, do not exist there. The
    namespace's one interface is the loopback; a port under 1024 binds with no sysctl
    and no capability of the host's; the hosts file points each name there."""
    name = f"review-pr-sandbox-test-{os.getpid()}"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as host_side:
        host_side.bind("\0" + name)
        host_side.listen(1)
        got = in_own_user_namespace(RELAY, str(tmp_path), name)
    assert got["model"] == "model:ping"
    assert got["second"] == "second:ping"
    assert got["second_at_localhost"] == "ConnectionRefusedError"
    assert got["other"] == "ConnectionRefusedError"
    assert got["abstract"] == "ConnectionRefusedError"
    assert got["ifs"] == ["lo"] and got["low"] == 443
    assert got["hosts"] == _sandbox_net.hosts([("localhost", 1), ("second.example", 1)])
    assert "127.0.0.1" in got["listening"]


def test_no_ipv6_still_serves_ipv4_and_no_ipv4_is_an_error(monkeypatch):
    real = socket.socket.bind

    def bind(sock, address):
        if sock.family == socket.AF_INET6:
            raise OSError(errno.EADDRNOTAVAIL, "no IPv6 here")
        return real(sock, address)

    monkeypatch.setattr(socket.socket, "bind", bind)
    listeners = _sandbox_net.listen(_sandbox_net.LOOPBACK, 0)
    assert [s.family for s in listeners] == [socket.AF_INET]
    for s in listeners:
        s.close()
    assert _sandbox_net.listen(("::1",), 0) == []
    with socket.create_server(("127.0.0.1", 0)) as taken, pytest.raises(OSError):
        _sandbox_net.listen(("127.0.0.1",), taken.getsockname()[1])


BIND_OPTIONS = ("--bind", "--bind-try", "--ro-bind", "--ro-bind-try", "--dev-bind")


def sandbox_argv(tmp_path, exits, **env):
    """_sandbox.sh's SBX for an agent whose exits are `exits`, built as run_panel builds
    it (sandbox_env, then sandbox_argv) in an environment holding `env` too, as a list.
    """
    script = (
        f'. "{HERE}/_sandbox.sh"; REVIEW_PR_RUN=t; SBX_EXITS={exits!r}; '
        f'sandbox_env && sandbox_argv "{tmp_path}/own" "{tmp_path}" 60 && '
        'python3 -c "import json, sys; print(json.dumps(sys.argv[1:]))" "${SBX[@]}"'
    )
    out = subprocess.run(
        ["bash", "-c", script],
        env=dict(os.environ, HOME=str(tmp_path / "home"), **env),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return json.loads(out)


def binds(argv):
    """bwrap's (option, source, destination) binds in `argv`."""
    rest = argv[argv.index("bwrap") + 1 :]
    return [tuple(rest[i : i + 3]) for i, tok in enumerate(rest) if tok in BIND_OPTIONS]


@pytest.mark.parametrize("mode", ["live", "replay"])
def test_every_sandbox_has_its_own_network_and_the_hosts_file_alone(tmp_path, mode):
    """A live review's sandbox as a replay's: _sandbox_run.py is handed the exits (and
    so makes the network namespace, _sandbox_run_test's order case), the sandbox's
    /etc/hosts is the one written for them, nothing binds the host's resolver file,
    and no proxy variable is passed in."""
    exits = json.dumps(_sandbox_net.exits(mode, "http://localhost:30000"))
    argv = sandbox_argv(
        tmp_path, exits, https_proxy="http://p:1", HTTPS_PROXY="http://p:1"
    )
    run_at = next(i for i, tok in enumerate(argv) if tok.endswith("_sandbox_run.py"))
    assert argv[run_at + 8 : run_at + 10] == [exits, "--"]
    got = binds(argv)
    assert ("--ro-bind", f"{tmp_path}/own.fs/net/hosts", "/etc/hosts") in got
    resolver = {"/etc/resolv.conf", os.path.realpath("/etc/resolv.conf")}
    assert [b for b in got if b[2] in resolver] == []
    assert not any("proxy" in tok.lower() for tok in argv[: argv.index("unshare")])


def test_the_sandbox_passes_the_agents_credential_variables_and_no_other(tmp_path):
    """Each variable Claude Code authenticates with reaches the agent; another
    provider's key, a cloud's token and any other CLAUDE_CODE_ variable do not."""
    creds = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN")
    others = (
        "ANTHROPIC_FOUNDRY_API_KEY",
        "ANTHROPIC_AWS_API_KEY",
        "AWS_BEARER_TOKEN_BEDROCK",
        "AWS_SECRET_ACCESS_KEY",
        "CLAUDE_CODE_CLIENT_KEY_PASSPHRASE",
    )
    argv = sandbox_argv(
        tmp_path,
        "[]",
        **{name: "s3cret" for name in creds + others},
        ANTHROPIC_BASE_URL="http://localhost:30000",
    )
    passed = argv[argv.index("-i") + 1 : argv.index("unshare")]
    names = {word.split("=", 1)[0] for word in passed}
    assert set(creds) <= names
    assert not names & set(others)
    assert "ANTHROPIC_BASE_URL" in names


LIVE_DRIVER = r"""
import json, os, socket, subprocess, sys, threading
here, fs, own, status, name = sys.argv[1:6]
sys.path.insert(0, here)
import _sandbox_run as s
s.unbounded = lambda m, t: ""
s.mount_fs = lambda own, size: fs
s.copy_back = lambda fs, own: None
s.die_with_parent = lambda: None
probe = '''
import json, socket
def ask(addr, port):
    try:
        with socket.create_connection((addr, port), timeout=5) as c:
            return c.recv(100).decode()
    except OSError as exc:
        return type(exc).__name__
def name(host):
    try:
        return socket.gethostbyname(host)
    except OSError as exc:
        return type(exc).__name__
def abstract(n):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        s.connect("\\0" + n)
        return "connected"
    except OSError as exc:
        return type(exc).__name__
print(json.dumps({"model": ask("localhost", %d), "other": ask("127.0.0.1", %d),
    "api": name("api.github.com"), "github": name("github.com"),
    "abstract": abstract(%r), "hosts": open("/etc/hosts").read()}))
'''
def server(answer):
    srv = socket.create_server(("127.0.0.1", 0))
    def serve():
        while True:
            conn, _ = srv.accept()
            with conn:
                conn.sendall(answer)
    threading.Thread(target=serve, daemon=True).start()
    return srv.getsockname()[1]
model, other = server(b"model"), server(b"other")
exits = json.dumps([["localhost", model], ["api.github.com", 443]])
bwrap = ["bwrap", "--unshare-all", "--share-net", "--die-with-parent", "--new-session",
         "--dev-bind", "/", "/", "--ro-bind", os.path.join(fs, "net", "hosts"),
         "/etc/hosts", "--proc", "/proc",
         # As _sandbox.sh's binds leave it out: /run, whose sockets (systemd-resolved's
         # varlink, D-Bus) are files, not the network namespace's.
         "--tmpfs", "/run", "--", sys.executable, "-I", "-c",
         probe % (model, other, name)]
rc = s.main([str(os.getppid()), status, "60", "1024", "64", "1024", own, exits, "--",
             *bwrap])
sys.exit(rc)
"""


def test_a_live_sandbox_reaches_its_exits_alone(tmp_path):
    """_sandbox_run.py's real network, relay and bwrap, with a live review's exits (the
    cgroup, the tmpfs and the copy back stubbed, as a host without cgroup v2 cannot give them): the
    model endpoint answers by its name; a service on the host's loopback and an abstract
    UNIX socket the host listens on do not; api.github.com resolves to the loopback
    address of its relay and github.com to nothing. A live sandbox that shared the
    host's network (the branch this replaced) reaches all of them."""
    name = f"review-pr-live-test-{os.getpid()}"
    (tmp_path / "own").mkdir()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as host_side:
        host_side.bind("\0" + name)
        host_side.listen(1)
        proc = subprocess.run(
            [
                "unshare",
                "--user",
                "--map-root-user",
                "--mount",
                "--",
                sys.executable,
                "-I",
                "-c",
                LIVE_DRIVER,
                str(HERE),
                str(tmp_path),
                str(tmp_path / "own"),
                str(tmp_path / "status.json"),
                name,
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert got["model"] == "model"
    assert got["other"] == "ConnectionRefusedError"
    assert got["abstract"] == "ConnectionRefusedError"
    addrs = _sandbox_net.addresses([("localhost", 1), _sandbox_net.GITHUB_API])
    assert got["api"] == addrs["api.github.com"][0]
    assert got["github"] == "gaierror"
    assert got["hosts"] == _sandbox_net.hosts(
        [("localhost", 1), _sandbox_net.GITHUB_API]
    )
