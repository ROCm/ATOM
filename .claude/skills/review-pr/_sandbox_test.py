# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""_sandbox_run, the part of an agent's sandbox between its cgroup and bwrap: its outcome
record (every failure before the agent runs is `setup`, the agent's own exit code is the
agent's whatever it is, a record left at `running` is `killed`), the time limit it
enforces from outside the sandbox, its verdict on the cgroup it runs in (bounded only
on cgroup v2, with the limits it was asked for), that it dies with its parent, the copy
back, and the environment _sandbox.sh passes the agent. Real bwrap where a case needs
one; the cgroup, the mount and the copy back stubbed, which a host without cgroup v2
cannot give. The real sandbox -- every bound enforced, no process outliving it -- is
_bounds_test.sh's and _panel_test.sh's, on a cgroup v2 runner."""

import contextlib
import errno
import json
import os
import pathlib
import signal
import subprocess
import sys
import threading
import time

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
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
    bwrap=BWRAP,
):
    return [
        str(os.getppid()) if parent is None else parent,
        str(status),
        secs,
        *bounds,
        "/nonexistent",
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
    return tmp_path


def record(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def raises(exc):
    def step(*_):
        raise exc

    return step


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
    real = _sandbox_run.write_status
    monkeypatch.setattr(
        _sandbox_run,
        "write_status",
        lambda p, rec: order.append(rec["phase"]) or real(p, rec),
    )
    status = stubbed / "status.json"
    assert _sandbox_run.main(args(status, ("sh", "-c", "exit 7"))) == 7
    assert order == ["pdeath", "setup", "fs", "running", "back", "done"]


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
    "s.copy_back = lambda fs, own: None; a = sys.argv[3:]; "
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


def sandbox_argv(tmp_path, **env):
    """_sandbox.sh's SBX for an agent, built as run_panel builds it (sandbox_env, then
    sandbox_argv) in an environment holding `env` too, as a list."""
    script = (
        f'. "{HERE}/_sandbox.sh"; REVIEW_PR_RUN=t; '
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


def test_the_sandbox_passes_the_agents_credential_variables_and_no_other(tmp_path):
    """Each variable Claude Code authenticates with reaches the agent; another
    provider's key, a cloud's token, any other CLAUDE_CODE_ variable and the runner's
    GitHub tokens do not."""
    creds = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN")
    others = (
        "ANTHROPIC_FOUNDRY_API_KEY",
        "ANTHROPIC_AWS_API_KEY",
        "AWS_BEARER_TOKEN_BEDROCK",
        "AWS_SECRET_ACCESS_KEY",
        "CLAUDE_CODE_CLIENT_KEY_PASSPHRASE",
        "GH_TOKEN",
        "GITHUB_TOKEN",
        "ATOM_BOT_TOKEN",
    )
    argv = sandbox_argv(
        tmp_path,
        **{name: "s3cret" for name in creds + others},
        ANTHROPIC_BASE_URL="http://localhost:30000",
    )
    passed = argv[argv.index("-i") + 1 : argv.index("unshare")]
    names = {word.split("=", 1)[0] for word in passed}
    assert set(creds) <= names
    assert not names & set(others)
    assert "ANTHROPIC_BASE_URL" in names
