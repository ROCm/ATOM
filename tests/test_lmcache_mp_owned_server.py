# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`lmcache.mp.owned_server`: an LMCache MP server that lives exactly as long
as the engine's front process (CPU only; a fake `lmcache` stands in)."""

import json
import os
import queue
import random
import signal
import socket
import subprocess
import sys
import textwrap
import threading
import time
from types import SimpleNamespace

import pytest

from atom.kv_transfer.offload.mp import owned_server as mod
from atom.kv_transfer.offload.mp.owned_server import (
    OWNED_SERVER_KEY,
    start_owned_server,
)

_FAKE = textwrap.dedent("""
    import signal, socket, sys, time
    args = sys.argv[1:]
    assert args[0] == "server", args
    if "--ignore-term" in args:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    def opt(name, default=None):  # the last occurrence, as argparse reads it
        vals = [args[i + 1] for i, a in enumerate(args[:-1]) if a == name]
        return vals[-1] if vals else default
    host, port = opt("--host"), int(opt("--port"))
    http_port = int(opt("--http-port", 8080))
    if "--fail" in args:
        sys.exit(3)
    if "--slow" in args:
        time.sleep(1.5)
    if "--hold" in args:
        time.sleep(120)  # until the test is done with it
    # Logged before listening: the engine may stop us as soon as we listen.
    print("ARGS", " ".join(args), flush=True)
    def listen(p):
        s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((host, p)); s.listen(8)
        return s
    socks = [listen(port)]
    if "--http-later" in args:
        time.sleep(1.5)
    if "--no-http" in args:
        time.sleep(120)
    if "--http-fail" in args:
        time.sleep(0.2)
        sys.exit(3)
    socks.append(listen(http_port))
    if "--die-after" in args:
        time.sleep(1)
        sys.exit(5)
    while True:
        time.sleep(60)
    """)

SIZE = ["--l1-size-gb", "1", "--eviction-policy", "LRU"]
L1 = [*SIZE, "--null-block-id", "-1"]


_PICKED: set[int] = set()


def _free_port():
    """A free port below the kernel's ephemeral range, new to this run.

    Not bind(0): that hands out a port the kernel also gives to outgoing
    connections, and on a busy host one of them takes it before the fake
    server binds it (EADDRINUSE)."""
    try:
        with open("/proc/sys/net/ipv4/ip_local_port_range") as f:
            first_ephemeral = int(f.read().split()[0])
    except (OSError, ValueError, IndexError):
        first_ephemeral = 32768
    low = 10000 if first_ephemeral > 11000 else 1024
    rng = random.Random()
    for _ in range(1000):
        port = rng.randrange(low, first_ephemeral)
        if port in _PICKED:
            continue
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
        _PICKED.add(port)
        return port
    pytest.fail(f"no free port in [{low}, {first_ephemeral})")


@pytest.fixture
def fake_bin(tmp_path):
    script = tmp_path / "fake_lmcache.py"
    script.write_text(_FAKE)
    return f"{sys.executable} {script}"


def _cfg(fake_bin, port, args=(), *, value=None, http_port=None, **extra):
    if value is None:
        value = [*L1, "--http-port", str(http_port or _free_port()), *args]
    return {
        "kv_connector": "lmcache_mp",
        "kv_role": "offload",
        "kv_connector_extra_config": {
            "lmcache.mp.host": "tcp://127.0.0.1",
            "lmcache.mp.port": port,
            "lmcache.mp.owned_server_bin": fake_bin,
            "lmcache.mp.owned_server_timeout": 20,
            OWNED_SERVER_KEY: value,
            **extra,
        },
    }


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # a zombie still answers kill(0): read its state
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(")")[-1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def _wait_dead(pid, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if not _alive(pid):
            return True
        time.sleep(0.1)
    return False


def _ports_free(*ports):
    for port in ports:
        mod._reserve_port(port).close()


def test_unset_or_false_starts_nothing(fake_bin):
    assert start_owned_server(None) is None
    lmcache_mp = {"kv_connector": "lmcache_mp", "kv_role": "offload"}
    assert start_owned_server(lmcache_mp) is None
    assert start_owned_server(_cfg(fake_bin, _free_port(), value=False)) is None
    moriio = {"kv_connector": "moriio", "kv_role": "kv_producer"}
    assert start_owned_server(moriio) is None


def test_the_connector_name_and_extras_are_read_as_config_reads_them(fake_bin):
    """An alias spelling, and the extras beside the name rather than in
    kv_connector_extra_config."""
    cfg = _cfg(fake_bin, _free_port())
    flat = {"kv_connector": " LMCache_MP ", **cfg["kv_connector_extra_config"]}
    server = start_owned_server(flat)
    assert server is not None
    server.stop()


def _spy_log_fd(monkeypatch, log_path):
    """The fds os.open gives for ``log_path``, and every os.close call."""
    opened, closed = [], []
    real_open, real_close = os.open, os.close

    def spy_open(path, *a, **k):
        fd = real_open(path, *a, **k)
        if str(path) == str(log_path):
            opened.append(fd)
        return fd

    def spy_close(fd):
        closed.append(fd)
        real_close(fd)

    monkeypatch.setattr(mod.os, "open", spy_open)
    monkeypatch.setattr(mod.os, "close", spy_close)
    return opened, closed


def test_popen_failure_closes_the_log_and_the_reservations(
    fake_bin, tmp_path, monkeypatch
):
    def boom(*a, **k):
        raise OSError("no exec")

    log_path = tmp_path / "l.log"
    opened, closed = _spy_log_fd(monkeypatch, log_path)
    monkeypatch.setattr(mod.subprocess, "Popen", boom)
    port, http_port = _free_port(), _free_port()
    log = {"lmcache.mp.owned_server_log": str(log_path)}
    with pytest.raises(OSError, match="no exec"):
        start_owned_server(_cfg(fake_bin, port, http_port=http_port, **log))
    assert len(opened) == 1 and closed.count(opened[0]) == 1
    _ports_free(port, http_port)


def test_an_interrupt_while_the_child_starts_closes_the_log_once(
    fake_bin, tmp_path, monkeypatch
):
    """Ctrl-C while the engine waits for its child to be created: the child is
    stopped, the log closed once, and the Ctrl-C (not an EBADF) propagates."""

    class InterruptedQueue:
        def __init__(self):
            self._q = queue.SimpleQueue()
            self._interrupted = False

        def put(self, item):
            self._q.put(item)

        def get(self, timeout=None):
            if not self._interrupted:
                self._interrupted = True
                raise KeyboardInterrupt
            return self._q.get()

    stopped = []
    real_stop = mod.OwnedLMCacheServer.stop

    def spy_stop(self):
        stopped.append(self.proc.pid)
        real_stop(self)

    log_path = tmp_path / "l.log"
    opened, closed = _spy_log_fd(monkeypatch, log_path)
    monkeypatch.setattr(mod, "queue", SimpleNamespace(SimpleQueue=InterruptedQueue))
    monkeypatch.setattr(mod.OwnedLMCacheServer, "stop", spy_stop)
    port, http_port = _free_port(), _free_port()
    log = {"lmcache.mp.owned_server_log": str(log_path)}
    with pytest.raises(KeyboardInterrupt):
        start_owned_server(_cfg(fake_bin, port, http_port=http_port, **log))
    assert stopped and _wait_dead(stopped[0])
    assert len(opened) == 1 and closed.count(opened[0]) == 1
    _ports_free(port, http_port)


def test_an_interrupt_after_the_child_is_handed_over_stops_it(
    fake_bin, tmp_path, monkeypatch
):
    """Ctrl-C right after the engine took the child off the queue: the child
    is still stopped, at once (no wait for an answer already taken), and the
    log closed once."""

    class TakenQueue(queue.SimpleQueue):
        def get(self, *a, **k):
            item = super().get(*a, **k)
            if not getattr(self, "_taken", False):
                self._taken = True
                raise KeyboardInterrupt
            return item

    stopped = []
    real_stop = mod.OwnedLMCacheServer.stop

    def spy_stop(self):
        stopped.append(self.proc.pid)
        real_stop(self)

    log_path = tmp_path / "l.log"
    opened, closed = _spy_log_fd(monkeypatch, log_path)
    monkeypatch.setattr(mod, "queue", SimpleNamespace(SimpleQueue=TakenQueue))
    monkeypatch.setattr(mod.OwnedLMCacheServer, "stop", spy_stop)
    port, http_port = _free_port(), _free_port()
    log = {"lmcache.mp.owned_server_log": str(log_path)}
    began = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        start_owned_server(_cfg(fake_bin, port, http_port=http_port, **log))
    assert time.monotonic() - began < 10  # not the 15 s stop grace
    assert stopped and _wait_dead(stopped[0])
    assert len(opened) == 1 and closed.count(opened[0]) == 1
    _ports_free(port, http_port)


@pytest.mark.parametrize("launched", [True, False])
def test_an_interrupted_thread_start_leaves_no_server(
    fake_bin, tmp_path, monkeypatch, launched
):
    """Ctrl-C inside Thread.start(): a watcher that was launched has its child
    stopped; one that never was leaves nothing to wait for. Either way the log
    is closed once and the error propagates."""

    class InterruptedThread(threading.Thread):
        def start(self):
            if launched:
                super().start()
            raise KeyboardInterrupt

    stopped = []
    real_stop = mod.OwnedLMCacheServer.stop

    def spy_stop(self):
        stopped.append(self.proc.pid)
        real_stop(self)

    log_path = tmp_path / "l.log"
    opened, closed = _spy_log_fd(monkeypatch, log_path)
    monkeypatch.setattr(mod, "threading", SimpleNamespace(Thread=InterruptedThread))
    monkeypatch.setattr(mod.OwnedLMCacheServer, "stop", spy_stop)
    monkeypatch.setattr(mod, "_STOP_GRACE_S", 2.0)
    port, http_port = _free_port(), _free_port()
    log = {"lmcache.mp.owned_server_log": str(log_path)}
    with pytest.raises(KeyboardInterrupt):
        start_owned_server(_cfg(fake_bin, port, http_port=http_port, **log))
    if launched:
        assert stopped and _wait_dead(stopped[0])
    else:
        assert not stopped
    assert len(opened) == 1 and closed.count(opened[0]) == 1
    _ports_free(port, http_port)


@pytest.mark.parametrize("multi", [False, True])
def test_starts_listens_on_both_ports_and_stops(fake_bin, tmp_path, multi):
    port, http_port = _free_port(), _free_port()
    log = tmp_path / "srv.log"
    cfg = _cfg(
        fake_bin,
        port,
        ["--chunk-size", "256", "--slow"],
        http_port=http_port,
        **{"lmcache.mp.owned_server_log": str(log)},
    )
    if multi:
        moriio = {"kv_connector": "moriio", "kv_role": "kv_producer"}
        cfg = {"kv_connector": "multi", "connectors": [moriio, cfg]}
    server = start_owned_server(cfg)
    try:
        assert mod._listener_owner(port, server.pid) is True
        assert mod._listener_owner(http_port, server.pid) is True
    finally:
        server.stop()
    assert _wait_dead(server.pid)
    server.stop()  # idempotent
    assert f"--host 127.0.0.1 --port {port} --l1-size-gb 1" in log.read_text()
    _ports_free(port, http_port)


@pytest.mark.parametrize("host", [None, "localhost", "tcp://localhost"])
def test_an_l1_manager_and_a_localhost_start(fake_bin, tmp_path, host):
    """`--l1-manager` stands in for the sizing flags, and localhost (the
    default, with or without a scheme) is given to the server as 127.0.0.1."""
    log = tmp_path / "srv.log"
    http_port = str(_free_port())
    value = ["--l1-manager", "x", "--null-block-id", "-1", "--http-port", http_port]
    log_key = {"lmcache.mp.owned_server_log": str(log)}
    cfg = _cfg(fake_bin, _free_port(), value=value, **log_key)
    extra = cfg["kv_connector_extra_config"]
    if host is None:
        del extra["lmcache.mp.host"]
    else:
        extra["lmcache.mp.host"] = host
    start_owned_server(cfg).stop()
    assert "--host 127.0.0.1 " in log.read_text()


@pytest.mark.parametrize(
    "value,extra,match",
    [
        (True, {}, "--l1-size-gb 64 --eviction-policy LRU"),
        ("", {}, "one string or a list"),
        ([], {}, "one string or a list"),
        (7, {}, "one string or a list"),
        (["--l1-size-gb", "8"], {}, "needs --eviction-policy to size"),
        ("--chunk-size 256", {}, "needs --l1-size-gb and --eviction-policy"),
        (SIZE, {}, "needs --null-block-id -1"),
        ([*L1, "--null-block-i", "0"], {}, "spell out --null-block-i in full"),
        ([*L1, "--http-p=9000"], {}, "spell out --http-p in full"),
        ([*L1, "--po", "1", "--hos", "0.0.0.0"], {}, "spell out --hos, --po in full"),
        ([*L1, "--null-block-id", "0"], {}, "needs --null-block-id -1"),
        ([*L1, "--port", "1"], {}, "--host/--port"),
        ([*L1, "--http-port", "5555"], {"lmcache.mp.port": 5555}, "--http-port"),
        (L1, {"lmcache.mp.host": "tcp://10.0.0.1"}, "loopback"),
        (L1, {"lmcache.mp.server_urls": "tcp://127.0.0.1:1"}, "server_urls"),
        (L1, {"lmcache.mp.port": 0}, r"must be in \[1, 65535\]"),
        (L1, {"lmcache.mp.port": 70000}, r"must be in \[1, 65535\]"),
        (L1, {"lmcache.mp.owned_server_timeout": float("nan")}, "finite"),
        (L1, {"lmcache.mp.owned_server_timeout": float("inf")}, "finite"),
        (L1, {"lmcache.mp.owned_server_timeout": 0}, "finite"),
        (L1, {"lmcache.mp.owned_server_timeout": -1}, "finite"),
    ],
)
def test_bad_configs_are_refused(fake_bin, value, extra, match):
    cfg = _cfg(fake_bin, _free_port(), value=value)
    cfg["kv_connector_extra_config"].update(extra)
    with pytest.raises((ValueError, TypeError), match=match):
        start_owned_server(cfg)


@pytest.mark.parametrize("which", ["mp", "http"])
def test_a_listener_already_on_either_port_is_refused(fake_bin, which):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        taken = s.getsockname()[1]
        port, http_port = (taken, None) if which == "mp" else (_free_port(), taken)
        with pytest.raises(RuntimeError, match=f"port {taken} already has a listener"):
            start_owned_server(_cfg(fake_bin, port, http_port=http_port))


@pytest.mark.parametrize("flag", ["--fail", "--http-fail"])
def test_a_server_that_exits_before_both_ports_listen_fails_the_start(fake_bin, flag):
    """--http-fail: the MP port listens, the HTTP one never does (taken
    elsewhere, say) and the server exits: that is no server."""
    with pytest.raises(RuntimeError, match="exited with rc 3"):
        start_owned_server(_cfg(fake_bin, _free_port(), [flag]))


def test_the_startup_timeout_bounds_a_server_that_never_gets_up(fake_bin):
    """Only the MP port listens: the start gives up at the timeout and stops
    the child."""
    started = time.monotonic()
    cfg = _cfg(fake_bin, _free_port(), ["--no-http"])
    cfg["kv_connector_extra_config"]["lmcache.mp.owned_server_timeout"] = 1
    with pytest.raises(TimeoutError, match="within 1s"):
        start_owned_server(cfg)
    assert time.monotonic() - started < 10


def test_an_interrupted_start_leaves_no_server(fake_bin, monkeypatch):
    """Ctrl-C (or any error) while waiting for the server stops it."""
    seen = []

    def interrupted(server, *a):
        seen.append(server.pid)
        raise KeyboardInterrupt

    monkeypatch.setattr(mod, "_wait_ready", interrupted)
    port, http_port = _free_port(), _free_port()
    with pytest.raises(KeyboardInterrupt):
        start_owned_server(_cfg(fake_bin, port, http_port=http_port))
    assert seen and _wait_dead(seen[0])
    _ports_free(port, http_port)


def test_the_server_dies_with_a_killed_engine(fake_bin, tmp_path):
    """SIGKILL of the engine's front process (no atexit, no unregister) takes
    the server with it: nothing is left holding the dead engine's pool."""
    port = _free_port()
    pidfile = tmp_path / "pid"
    child = textwrap.dedent(f"""
        import json, sys, time
        from atom.kv_transfer.offload.mp.owned_server import start_owned_server
        s = start_owned_server(json.loads(sys.argv[1]))
        open({str(pidfile)!r}, "w").write(str(s.pid))
        time.sleep(600)
        """)
    engine = subprocess.Popen(
        [sys.executable, "-c", child, json.dumps(_cfg(fake_bin, port))],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    try:
        end = time.monotonic() + 30
        while not (pidfile.exists() and pidfile.read_text()):
            assert engine.poll() is None and time.monotonic() < end
            time.sleep(0.1)
        server_pid = int(pidfile.read_text())
        assert _alive(server_pid)
        engine.send_signal(signal.SIGKILL)
        engine.wait()
        assert _wait_dead(server_pid), "owned server outlived its killed engine"
        # the port is free again: the next engine can own a fresh server
        end = time.monotonic() + 10
        while mod._listener_inodes(port):
            if time.monotonic() > end:
                pytest.fail("port still listening after the engine died")
            time.sleep(0.1)
    finally:
        if engine.poll() is None:
            engine.kill()


def _start_in_thread(cfg):
    """start_owned_server(cfg) on a thread; its server or exception lands in box."""
    box = {}

    def run():
        try:
            box["server"] = start_owned_server(cfg)
        except (OSError, RuntimeError, ValueError) as exc:
            box["error"] = exc

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t, box


def test_a_failed_prctl_fails_the_start(fake_bin, monkeypatch):
    """Without PR_SET_PDEATHSIG the server would outlive a killed engine: the
    shim exits instead of exec'ing it (an invalid option stands in for a denied
    prctl)."""
    shim = mod._DIE_WITH_PARENT.replace(".prctl(1, ", ".prctl(-1, ")
    assert shim != mod._DIE_WITH_PARENT
    monkeypatch.setattr(mod, "_DIE_WITH_PARENT", shim)
    port, http_port = _free_port(), _free_port()
    with pytest.raises(RuntimeError, match="exited with rc 1"):
        start_owned_server(_cfg(fake_bin, port, http_port=http_port))
    _ports_free(port, http_port)


def test_the_shim_quits_when_the_engine_is_already_gone():
    """The engine died between the fork and prctl: the shim exits rather than
    exec a server no death signal ties to an engine."""

    def run(parent):
        argv = [sys.executable, "-I", "-c", mod._DIE_WITH_PARENT, str(parent)]
        return subprocess.call([*argv, sys.executable, "-c", "pass"])

    assert run(os.getpid()) == 0  # its parent: the server is exec'd
    assert run(os.getpid() + 1) == 1  # any other: it quits


def test_the_lmcache_on_path_is_one_argument(fake_bin, tmp_path, monkeypatch):
    """Found on PATH, the executable's path is kept whole, spaces and all;
    only the `owned_server_bin` override is a command to split."""
    bindir = tmp_path / "my env"
    bindir.mkdir()
    (bindir / "lmcache").write_text(f'#!/bin/sh\nexec {fake_bin} "$@"\n')
    (bindir / "lmcache").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    cfg = _cfg(fake_bin, _free_port())
    del cfg["kv_connector_extra_config"]["lmcache.mp.owned_server_bin"]
    start_owned_server(cfg).stop()


def test_no_lmcache_executable_is_refused(fake_bin, monkeypatch):
    monkeypatch.setattr(mod.shutil, "which", lambda name: None)
    port, http_port = _free_port(), _free_port()
    cfg = _cfg(fake_bin, port, http_port=http_port)
    del cfg["kv_connector_extra_config"]["lmcache.mp.owned_server_bin"]
    with pytest.raises(FileNotFoundError, match="no `lmcache` executable"):
        start_owned_server(cfg)
    _ports_free(port, http_port)


def test_the_server_outlives_the_thread_that_started_it(fake_bin):
    """PR_SET_PDEATHSIG follows the forking thread: an engine built on a
    worker thread that then ends keeps its server."""
    started, box = _start_in_thread(_cfg(fake_bin, _free_port()))
    started.join(30)
    server = box.get("server")
    assert server is not None, box.get("error")
    try:
        time.sleep(1.5)
        assert _alive(server.pid)
    finally:
        server.stop()


def test_a_server_that_exits_on_its_own_is_logged(fake_bin, monkeypatch):
    errors = []
    monkeypatch.setattr(mod.logger, "error", lambda *a: errors.append(a))
    server = start_owned_server(_cfg(fake_bin, _free_port(), ["--die-after"]))
    try:
        assert _wait_dead(server.pid)
        end = time.monotonic() + 5
        while not errors and time.monotonic() < end:
            time.sleep(0.05)
        assert errors and errors[0][-1] == 5
    finally:
        server.stop()


def test_stop_reaches_a_wrapper_scripts_server(fake_bin, tmp_path):
    wrapper = tmp_path / "lmcache-wrapper"
    wrapper.write_text(f'#!/bin/sh\n{fake_bin} "$@"\n')  # no exec: sh stays
    wrapper.chmod(0o755)
    server = start_owned_server(_cfg(str(wrapper), _free_port()))
    tree = mod._process_tree(server.pid)
    assert len(tree) > 1
    server.stop()
    assert all(_wait_dead(pid) for pid in tree)


def _wait_starting(port, box, timeout=10.0):
    """Until the engine on the thread has reserved the port and its (slow)
    server child exists: it is past its pre-start checks and not listening."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        assert "error" not in box, box["error"]
        for pid in os.listdir("/proc"):
            if not pid.isdigit():
                continue
            try:
                with open(f"/proc/{pid}/cmdline", "rb") as f:
                    argv = f.read().split(b"\0")
            except OSError:
                continue
            if (
                (b"--slow" in argv or b"--hold" in argv)
                and str(port).encode() in argv
                and b"server" in argv
            ):
                return
        time.sleep(0.02)
    pytest.fail(f"no server child started on port {port}: {box}")


@pytest.mark.parametrize("shared", ["mp", "http"])
def test_two_engines_on_one_port_the_second_fails(fake_bin, shared):
    """The first engine's server is still starting (not yet listening) when a
    second engine starts on its MP or its HTTP port. The second must fail, not
    later adopt the first one's server or lose the port to it."""
    port, http_port = _free_port(), _free_port()
    first, box = _start_in_thread(_cfg(fake_bin, port, ["--slow"], http_port=http_port))
    _wait_starting(port, box)
    second = (
        _cfg(fake_bin, port)
        if shared == "mp"
        else _cfg(fake_bin, _free_port(), http_port=http_port)
    )
    with pytest.raises(RuntimeError, match="reserved by another engine"):
        start_owned_server(second)
    first.join(30)
    server = box.get("server")
    assert server is not None, box.get("error")
    try:
        assert _alive(server.pid)
    finally:
        server.stop()
    # released with the server: the ports can be owned again
    start_owned_server(_cfg(fake_bin, port, http_port=http_port)).stop()


def test_a_foreign_listener_mid_startup_fails_closed(fake_bin):
    """Someone else opens the port while our server is starting: the start
    fails rather than taking their listener for our server, and our child is
    not left behind."""
    port = _free_port()
    # --hold: the child stays alive without listening, so the startup loop
    # meets the squatter on its next poll however loaded the host is.
    starting, box = _start_in_thread(_cfg(fake_bin, port, ["--hold"]))
    _wait_starting(port, box)
    with socket.socket() as squatter:
        squatter.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        squatter.bind(("127.0.0.1", port))
        squatter.listen(1)
        starting.join(30)
        assert not starting.is_alive()
        assert "server" not in box
        assert isinstance(box.get("error"), RuntimeError)
        assert "belongs to another process" in str(box["error"])
    # the reservation went with the failed start
    start_owned_server(_cfg(fake_bin, port)).stop()


class _EngineStop(Exception):
    pass


def _engine_start(monkeypatch, kv_transfer_config):
    """LLMEngine._start up to its core manager, which records and then fails;
    `close` runs as `__init__` runs it on a failed start. Returns the events."""
    from atom.model_engine import llm_engine

    events = []

    class FakeServer:
        def stop(self):
            events.append("server stop")

    def fake_start(cfg):
        events.append("server start")
        return FakeServer()

    class FakeCoreManager:
        def __init__(self, config):
            events.append("core manager")
            raise _EngineStop

    monkeypatch.setattr(mod, "start_owned_server", fake_start)
    monkeypatch.setattr(llm_engine, "InputOutputProcessor", lambda *a, **k: None)
    monkeypatch.setattr(llm_engine, "CoreManager", FakeCoreManager)
    engine = llm_engine.LLMEngine.__new__(llm_engine.LLMEngine)
    engine.tokenizer = None
    engine._weight_session = False
    config = SimpleNamespace(
        kv_transfer_config=kv_transfer_config,
        enable_rapidserve=False,
        kv_cache_block_size=16,
    )
    with pytest.raises(_EngineStop):
        engine._start(config, {})
    engine.close()
    return events, engine


@pytest.mark.parametrize("offload", [True, False])
def test_the_engine_starts_its_server_before_its_workers(monkeypatch, offload):
    """And an engine without a kv_transfer_config starts none."""
    events, engine = _engine_start(monkeypatch, _cfg("x", 5555) if offload else {})
    want = ["server start", "core manager", "server stop"]
    assert events == (want if offload else want[1:2])
    assert getattr(engine, "owned_processes", []) == []


def test_close_stops_the_server_after_the_workers_even_when_they_fail():
    """The workers unregister their KV pools from the server first; a failing
    worker shutdown still stops it."""
    from atom.model_engine.llm_engine import LLMEngine

    events = []

    class Workers:
        def close(self):
            events.append("workers close")
            raise RuntimeError("workers")

    engine = LLMEngine.__new__(LLMEngine)
    engine._weight_session = False
    engine.core_mgr = Workers()
    engine.owned_processes = [
        SimpleNamespace(stop=lambda name=name: events.append(f"{name} stop"))
        for name in ("first", "second")
    ]
    with pytest.raises(RuntimeError, match="workers"):
        engine.close()
    assert events == ["workers close", "second stop", "first stop"]
    assert engine.owned_processes == []


def test_async_shutdown_stops_the_server_after_the_workers():
    """The rollout engine tears down with `shutdown`, not `close`: its owned
    processes stop there too, after the workers."""
    from atom.rollout.async_engine import AsyncLLMEngine

    events = []
    engine = AsyncLLMEngine.__new__(AsyncLLMEngine)
    engine.core_mgr = SimpleNamespace(close=lambda: events.append("workers close"))
    engine.owned_processes = [SimpleNamespace(stop=lambda: events.append("stop"))]
    engine.shutdown()
    assert events == ["workers close", "stop"]
    assert engine.owned_processes == []


def test_stop_kills_a_server_that_ignores_sigterm(fake_bin, monkeypatch):
    monkeypatch.setattr(mod, "_STOP_GRACE_S", 0.5)
    server = start_owned_server(_cfg(fake_bin, _free_port(), ["--ignore-term"]))
    server.stop()
    assert server.proc.returncode == -signal.SIGKILL


def test_a_forked_child_leaves_its_parents_server_alone(fake_bin):
    """os.fork() copies the server object and its atexit hook; the child's
    stop is a no-op, and returns at once."""
    server = start_owned_server(_cfg(fake_bin, _free_port()))
    try:
        child = os.fork()
        if child == 0:
            code = 1
            try:
                server.stop()
                code = 0
            finally:
                os._exit(code)
        _, status = os.waitpid(child, 0)
        assert os.waitstatus_to_exitcode(status) == 0
        assert _alive(server.pid) and server.proc.poll() is None
    finally:
        server.stop()
    assert _wait_dead(server.pid)


def test_a_forked_child_does_not_keep_the_ports_reserved(fake_bin):
    """A forked child that outlives its engine's server: the next engine can
    still own the same ports."""
    port, http_port = _free_port(), _free_port()
    server = start_owned_server(_cfg(fake_bin, port, http_port=http_port))
    child = os.fork()
    if child == 0:
        time.sleep(60)
        os._exit(0)
    try:
        server.stop()
        start_owned_server(_cfg(fake_bin, port, http_port=http_port)).stop()
    finally:
        os.kill(child, signal.SIGKILL)
        os.waitpid(child, 0)


def test_stop_reaches_a_wrapped_server_that_ignores_sigterm(
    fake_bin, tmp_path, monkeypatch
):
    """SIGTERM ends the wrapper, not its server: stop still kills the server
    before it frees the ports."""
    monkeypatch.setattr(mod, "_STOP_GRACE_S", 0.5)
    wrapper = tmp_path / "lmcache-wrapper"
    wrapper.write_text(f'#!/bin/sh\n{fake_bin} "$@"\n')  # no exec: sh stays
    wrapper.chmod(0o755)
    port, http_port = _free_port(), _free_port()
    cfg = _cfg(str(wrapper), port, ["--ignore-term"], http_port=http_port)
    server = start_owned_server(cfg)
    tree = mod._process_tree(server.pid)
    assert len(tree) > 1
    server.stop()
    assert all(_wait_dead(pid, 5) for pid in tree)
    assert not mod._listener_inodes(port) and not mod._listener_inodes(http_port)


def test_a_server_that_exited_keeps_its_pid_until_stop_and_stop_runs_once(
    fake_bin, monkeypatch
):
    """Its pid is its group's id, which stop signals: it stays unreaped (a
    zombie no other process can reuse) until stop has ended the group. Then
    stop reaps it, and a later stop (the atexit hook's) signals nothing."""
    server = start_owned_server(_cfg(fake_bin, _free_port(), ["--die-after"]))
    try:
        end = time.monotonic() + 10
        while server.exit_status() is None:
            assert time.monotonic() < end
            time.sleep(0.05)
        time.sleep(0.5)  # the watcher has seen it exit
        with open(f"/proc/{server.pid}/stat") as f:
            assert f.read().rsplit(")", 1)[1].split()[0] == "Z"
        assert server.proc.returncode is None and server.exit_status() == 5
    finally:
        server.stop()
    assert server.proc.returncode == 5
    # Its pid is free now: stand in for another group that took the number.
    signals = []
    monkeypatch.setattr(mod, "_group_alive", lambda pgid: True)
    monkeypatch.setattr(mod.os, "killpg", lambda *a: signals.append(a))
    server.stop()
    assert signals == []


def test_the_last_http_port_counts_as_lmcache_reads_it(fake_bin):
    port, first, last = _free_port(), _free_port(), _free_port()
    args = ["--http-port", str(first), "--http-port", str(last)]
    server = start_owned_server(_cfg(fake_bin, port, value=[*L1, *args]))
    try:
        assert server.http_port == last
        assert mod._listener_owner(last, server.pid) is True
    finally:
        server.stop()


def test_a_foreign_listener_beside_ours_fails_closed(fake_bin):
    """Our server listens on 127.0.0.1:port, someone else on 127.0.0.2:port
    before the start is done: the port is not only ours, and the start fails."""
    port = _free_port()
    starting, box = _start_in_thread(_cfg(fake_bin, port, ["--http-later"]))
    end = time.monotonic() + 10
    while not mod._listener_inodes(port):
        assert time.monotonic() < end and "error" not in box, box
        time.sleep(0.02)
    with socket.socket() as squatter:
        squatter.bind(("127.0.0.2", port))
        squatter.listen(1)
        starting.join(30)
        assert not starting.is_alive()
        assert "server" not in box
        assert "belongs to another process" in str(box.get("error"))
