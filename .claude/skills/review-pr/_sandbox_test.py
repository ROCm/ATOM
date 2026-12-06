# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""_sandbox_run, the part of an agent's sandbox between its cgroup and bwrap: its verdict
on the cgroup it runs in (bounded only on cgroup v2, with the limits it was asked
for), its arguments, that it dies with its parent, and that the copy back leaves the
host directory exactly what the agent left; and _sandbox_net, the relays of a replay's
sandbox to the model endpoint. The real sandbox -- every bound enforced, no process
outliving it, a replay's network the model alone -- is _bounds_test.sh's,
_panel_test.sh's and _net_test.sh's, on a cgroup v2 runner."""

import errno
import json
import pathlib
import signal
import socket
import subprocess
import sys
import threading

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _sandbox_net
import _sandbox_run

# prctl(2)
PR_GET_PDEATHSIG = 2


@pytest.mark.parametrize(
    "argv, name",
    [
        (["8x", "64", "1024"], "ATOM_SANDBOX_MEMORY"),
        (["1024", "", "1024"], "ATOM_SANDBOX_TASKS"),
        (["1024", "64", "0"], "ATOM_SANDBOX_FS"),
        (["1024", "-1", "1024"], "ATOM_SANDBOX_TASKS"),
    ],
)
def test_a_bound_that_is_not_a_positive_number_is_a_setup_failure(argv, name, capsys):
    """125 and the bound it names, before anything else: never a traceback."""
    assert _sandbox_run.main([*argv, "/nonexistent", "-", "-", "--", "true"]) == 125
    assert name in capsys.readouterr().err


def test_a_python_older_than_it_needs_is_a_setup_failure(monkeypatch, capsys):
    """str.removeprefix is 3.9's: an older python3 on the runner is refused with 125
    and says so, before anything runs."""
    newer = sys.version_info[0] + 1
    monkeypatch.setattr(_sandbox_run, "PYTHON", (newer, 0))
    asked = []
    monkeypatch.setattr(_sandbox_run, "unbounded", lambda m, t: asked.append(m) or "")
    argv = ["1024", "64", "1024", "/nonexistent", "-", "-", "--", "true"]
    assert _sandbox_run.main(argv) == 125
    assert f"it needs {newer}.0 or later" in capsys.readouterr().err
    assert asked == [], "nothing else ran"


@pytest.mark.parametrize(
    "argv",
    [
        ["1024", "64"],
        # The command line before the model endpoint was one: no host, no port.
        ["1024", "64", "1024", "/nonexistent", "--", "bwrap", "true"],
    ],
)
def test_a_wrong_command_line_is_a_setup_failure(argv, monkeypatch, capsys):
    asked = []
    monkeypatch.setattr(_sandbox_run, "unbounded", lambda m, t: asked.append(m) or "")
    assert _sandbox_run.main(argv) == 125
    assert "usage" in capsys.readouterr().err and asked == []


def test_any_failure_before_bwrap_is_a_setup_failure(monkeypatch, capsys):
    """Not only the failures it expects: whatever raises before bwrap runs is 125."""
    monkeypatch.setattr(_sandbox_run, "unbounded", lambda m, t: "")
    monkeypatch.setattr(_sandbox_run, "die_with_parent", lambda: None)

    def broken(own, size):
        raise AttributeError("'str' object has no attribute 'removeprefix'")

    monkeypatch.setattr(_sandbox_run, "mount_fs", broken)
    assert (
        _sandbox_run.main(
            ["1024", "64", "1024", "/nonexistent", "-", "-", "--", "true"]
        )
        == 125
    )
    assert "AttributeError" in capsys.readouterr().err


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


def test_it_asks_to_die_with_its_parent_before_bwrap_runs(monkeypatch, tmp_path):
    order = []
    monkeypatch.setattr(_sandbox_run, "unbounded", lambda m, t: "")
    monkeypatch.setattr(_sandbox_run, "die_with_parent", lambda: order.append("pdeath"))
    monkeypatch.setattr(_sandbox_run, "mount_fs", lambda own, size: order.append("fs"))
    monkeypatch.setattr(_sandbox_run, "copy_back", lambda fs, own: order.append("back"))

    class Done:
        returncode = 7

    def run(argv, check):
        order.append("bwrap")
        return Done()

    monkeypatch.setattr(_sandbox_run.subprocess, "run", run)
    assert (
        _sandbox_run.main(
            ["1024", "64", "1024", str(tmp_path), "-", "-", "--", "bwrap"]
        )
        == 7
    )
    assert order == ["pdeath", "fs", "bwrap", "back"]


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
    assert _sandbox_net.listen_at("gw.example.com") == _sandbox_net.LOOPBACK
    assert _sandbox_net.listen_at("127.0.0.1") == ("127.0.0.1",)
    with pytest.raises(_sandbox_net.NetError):
        _sandbox_net.listen_at("10.1.2.3")
    hosts = _sandbox_net.hosts("gw.example.com")
    assert hosts == "127.0.0.1 localhost gw.example.com\n::1 localhost gw.example.com\n"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def echo_server():
    """A TCP server on the host's loopback that answers each line with "model:" + it."""
    srv = socket.create_server(("127.0.0.1", 0))

    def serve():
        while True:
            conn, _ = srv.accept()
            with conn:
                conn.sendall(b"model:" + conn.recv(100))

    threading.Thread(target=serve, daemon=True).start()
    return srv.getsockname()[1]


def test_the_two_relays_carry_a_connection_to_the_endpoint_and_back(
    tmp_path, monkeypatch
):
    """bridge's listener at the loopback -> the unix socket -> forward -> the endpoint,
    and the answer back, bytes as they are; the socket bound by its name, so a deep
    directory (over a socket path's 107 bytes) is no limit. The bridge reaches it by a
    short path, as it does in the sandbox (/run/review-pr-net)."""
    deep = tmp_path / ("d" * 60) / ("e" * 60)
    deep.mkdir(parents=True)
    relay = _sandbox_net.forward(str(deep), "model.sock", "127.0.0.1", echo_server())
    (tmp_path / "net").symlink_to(deep, target_is_directory=True)
    monkeypatch.chdir(tmp_path)  # a short path to it, wherever tmp_path is
    port = free_port()
    _sandbox_net.listen("net/model.sock", "127.0.0.1", port)
    with socket.create_connection(("127.0.0.1", port), timeout=5) as c:
        c.sendall(b"ping")
        assert c.recv(100) == b"model:ping"
    _sandbox_net.stop(relay)


def test_a_bridge_that_cannot_listen_is_a_setup_failure(tmp_path, capsys):
    with socket.create_server(("127.0.0.1", 0)) as taken:
        port = taken.getsockname()[1]
        argv = ["bridge", str(tmp_path / "s"), "127.0.0.1", str(port), "--", "true"]
        assert _sandbox_net.main(argv) == 125
    assert "sandbox network" in capsys.readouterr().err


def test_the_bridges_exit_code_is_the_commands(tmp_path):
    port = free_port()
    argv = [
        "bridge",
        str(tmp_path / "s"),
        "127.0.0.1",
        str(port),
        "--",
        "sh",
        "-c",
        "exit 7",
    ]
    assert _sandbox_net.main(argv) == 7


def test_model_net_writes_the_sandboxs_hosts_and_bridge_and_relays(
    tmp_path, monkeypatch
):
    """Step 5 of _sandbox_run: what the sandbox binds (net/hosts over /etc/hosts, the
    bridge it starts in) and the relay's socket, in the agent's filesystem."""
    relay = _sandbox_run.model_net(str(tmp_path), "localhost", echo_server())
    net = tmp_path / _sandbox_run.NET
    assert (net / _sandbox_run.HOSTS).read_text() == _sandbox_net.hosts("localhost")
    bridge = (net / _sandbox_run.BRIDGE).read_bytes()
    assert bridge == pathlib.Path(_sandbox_net.__file__).read_bytes()
    with socket.socket(socket.AF_UNIX) as s:
        monkeypatch.chdir(net)  # by its name: tmp_path may be deeper than 107 bytes
        s.connect(_sandbox_run.SOCKET)
        s.sendall(b"x")
        assert s.recv(100) == b"model:x"
    _sandbox_net.stop(relay)


def test_an_endpoint_off_the_loopback_is_refused_before_bwrap(
    monkeypatch, capsys, tmp_path
):
    monkeypatch.setattr(_sandbox_run, "unbounded", lambda m, t: "")
    monkeypatch.setattr(_sandbox_run, "die_with_parent", lambda: None)
    monkeypatch.setattr(_sandbox_run, "mount_fs", lambda own, size: str(tmp_path))
    ran = []
    monkeypatch.setattr(_sandbox_run.subprocess, "run", lambda *a, **k: ran.append(a))
    argv = ["1024", "64", "1024", "/nonexistent", "10.1.2.3", "8000", "--", "true"]
    assert _sandbox_run.main(argv) == 125
    assert "NetError" in capsys.readouterr().err and ran == []


def test_own_network_is_a_loopback_alone_with_every_port_open():
    """Step 5's namespace, in a user namespace of its own as the sandbox's
    (`unshare -Ur`): the loopback is its one interface and up, and a port under 1024
    opens to a bind in it with no capability (ip_unprivileged_port_start 0)."""
    code = (
        "import json, socket, sys; sys.path.insert(0, sys.argv[1]); import _sandbox_run; "
        "_sandbox_run.own_network(); s = socket.create_server(('127.0.0.1', 443)); "
        "socket.create_connection(('127.0.0.1', 443), timeout=5).close(); "
        "print(json.dumps({'ifs': [n for _, n in socket.if_nameindex()], "
        "'start': open(_sandbox_run.UNPRIVILEGED_PORTS).read().strip()}))"
    )
    argv = [
        "unshare",
        "--user",
        "--map-root-user",
        sys.executable,
        "-c",
        code,
        str(HERE),
    ]
    got = subprocess.run(argv, capture_output=True, text=True, check=True).stdout
    assert json.loads(got) == {"ifs": ["lo"], "start": "0"}
