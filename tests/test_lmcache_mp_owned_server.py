# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""`lmcache.mp.owned_server`: an LMCache MP server that lives exactly as long
as the engine's front process (CPU only; a fake `lmcache` stands in)."""

import json
import os
import signal
import socket
import subprocess
import sys
import textwrap
import threading
import time

import pytest

from atom.kv_transfer.offload.mp.owned_server import (
    OWNED_SERVER_KEY,
    start_owned_server,
)

_FAKE = textwrap.dedent("""
    import socket, sys, time
    args = sys.argv[1:]
    assert args[0] == "server", args
    host = args[args.index("--host") + 1]; port = int(args[args.index("--port") + 1])
    if "--fail" in args:
        sys.exit(3)
    if "--slow" in args:
        time.sleep(1.5)
    if "--hold" in args:
        time.sleep(120)  # until the test is done with it
    # Logged before listening: the engine may stop us as soon as we listen.
    print("ARGS", " ".join(args), flush=True)
    s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((host, port)); s.listen(8)
    while True:
        c, _ = s.accept(); c.close()
    """)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def fake_bin(tmp_path):
    script = tmp_path / "fake_lmcache.py"
    script.write_text(_FAKE)
    return f"{sys.executable} {script}"


def _cfg(fake_bin, port, value, **extra):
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


def test_unset_or_false_starts_nothing(fake_bin):
    assert start_owned_server(None) is None
    assert start_owned_server("") is None
    assert (
        start_owned_server({"kv_connector": "lmcache_mp", "kv_role": "offload"}) is None
    )
    assert start_owned_server(_cfg(fake_bin, _free_port(), False)) is None
    assert (
        start_owned_server({"kv_connector": "moriio", "kv_role": "kv_producer"}) is None
    )


def test_single_quoted_configs_parse_like_config(fake_bin):
    # Config falls back to ast.literal_eval; offload-off configs written as a
    # Python dict must not break engine start.
    assert (
        start_owned_server("{'kv_connector': 'moriio', 'kv_role': 'kv_producer'}")
        is None
    )
    assert (
        start_owned_server("{'kv_connector': 'lmcache_mp', 'kv_role': 'offload'}")
        is None
    )
    assert start_owned_server("not a dict at all") is None
    port = _free_port()
    server = start_owned_server(repr(_cfg(fake_bin, port, True)))
    try:
        assert server is not None and _alive(server.pid)
    finally:
        server.stop()


def test_popen_failure_closes_the_log(fake_bin, tmp_path, monkeypatch):
    import atom.kv_transfer.offload.mp.owned_server as mod

    opened = []
    real_open = open

    def spy_open(*a, **k):
        f = real_open(*a, **k)
        opened.append(f)
        return f

    def boom(*a, **k):
        raise OSError("no exec")

    monkeypatch.setattr(mod, "open", spy_open, raising=False)
    monkeypatch.setattr(mod.subprocess, "Popen", boom)
    with pytest.raises(OSError, match="no exec"):
        start_owned_server(
            _cfg(
                fake_bin,
                _free_port(),
                True,
                **{"lmcache.mp.owned_server_log": str(tmp_path / "l.log")},
            )
        )
    assert opened and all(f.closed for f in opened)


@pytest.mark.parametrize("as_json", [False, True])
@pytest.mark.parametrize("multi", [False, True])
def test_starts_listens_and_stops(fake_bin, tmp_path, as_json, multi):
    port = _free_port()
    log = tmp_path / "srv.log"
    cfg = _cfg(
        fake_bin,
        port,
        ["--chunk-size", "256", "--slow"],
        **{"lmcache.mp.owned_server_log": str(log)},
    )
    if multi:
        cfg = {
            "kv_connector": "multi",
            "connectors": [{"kv_connector": "moriio", "kv_role": "kv_producer"}, cfg],
        }
    server = start_owned_server(json.dumps(cfg) if as_json else cfg)
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=2):
            pass
        assert _alive(server.pid)
    finally:
        server.stop()
    assert _wait_dead(server.pid)
    server.stop()  # idempotent
    assert f"--host 127.0.0.1 --port {port} --chunk-size 256" in log.read_text()


def test_string_args_are_shell_split(fake_bin, tmp_path):
    port = _free_port()
    log = tmp_path / "srv.log"
    server = start_owned_server(
        _cfg(
            fake_bin,
            port,
            "--l1-size-gb 64 --eviction-policy LRU",
            **{"lmcache.mp.owned_server_log": str(log)},
        )
    )
    server.stop()
    assert "--l1-size-gb 64 --eviction-policy LRU" in log.read_text()


def test_a_listener_already_on_the_port_is_refused(fake_bin):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        port = s.getsockname()[1]
        with pytest.raises(RuntimeError, match="already has a listener"):
            start_owned_server(_cfg(fake_bin, port, True))


def test_a_server_that_exits_early_fails_the_start(fake_bin):
    with pytest.raises(RuntimeError, match="exited with rc 3"):
        start_owned_server(_cfg(fake_bin, _free_port(), ["--fail"]))


@pytest.mark.parametrize(
    "value,extra,match",
    [
        (["--port", "1"], {}, "--host/--port"),
        (True, {"lmcache.mp.host": "tcp://10.0.0.1"}, "loopback"),
        (True, {"lmcache.mp.server_urls": "tcp://127.0.0.1:1"}, "server_urls"),
        (7, {}, "must be true"),
    ],
)
def test_bad_configs_are_refused(fake_bin, value, extra, match):
    with pytest.raises((ValueError, TypeError), match=match):
        start_owned_server(_cfg(fake_bin, _free_port(), value, **extra))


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
        [sys.executable, "-c", child, json.dumps(_cfg(fake_bin, port, True))],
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
        from atom.kv_transfer.offload.mp.owned_server import _listener_inodes

        end = time.monotonic() + 10
        while _listener_inodes(port):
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
        except BaseException as exc:  # noqa: BLE001
            box["error"] = exc

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t, box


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


def test_two_engines_on_one_port_the_second_fails(fake_bin):
    """The race the probe alone left open: the first engine's server is still
    starting (not yet listening) when a second engine starts on the same port.
    The second must fail, not later adopt the first one's server."""
    port = _free_port()
    first, box = _start_in_thread(_cfg(fake_bin, port, ["--slow"]))
    _wait_starting(port, box)
    with pytest.raises(RuntimeError, match="reserved by another engine"):
        start_owned_server(_cfg(fake_bin, port, True))
    first.join(30)
    server = box.get("server")
    assert server is not None, box.get("error")
    try:
        assert _alive(server.pid)
    finally:
        server.stop()
    # released with the server: the port can be owned again
    again = start_owned_server(_cfg(fake_bin, port, True))
    again.stop()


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
    start_owned_server(_cfg(fake_bin, port, True)).stop()


def test_our_listener_is_recognised_as_ours(fake_bin):
    from atom.kv_transfer.offload.mp import owned_server as mod

    port = _free_port()
    server = start_owned_server(_cfg(fake_bin, port, True))
    stranger = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        assert mod._listener_owner(port, server.pid) is True
        assert mod._listener_owner(port, stranger.pid) is False
    finally:
        stranger.kill()
        stranger.wait()
        server.stop()
    assert mod._listener_owner(port, server.pid) is None


def test_the_reservation_covers_the_port_on_every_host():
    """127.0.0.1 and ::1 on one port are one port to the listener checks, so
    they are one reservation too."""
    from atom.kv_transfer.offload.mp import owned_server as mod

    port = _free_port()
    lock = mod._reserve_port("127.0.0.1", port)
    try:
        for host in ("::1", "localhost", "0.0.0.0"):
            with pytest.raises(RuntimeError, match="reserved by another engine"):
                mod._reserve_port(host, port)
    finally:
        lock.close()
    mod._reserve_port("::1", port).close()


class _EngineStop(Exception):
    pass


def _engine_start(monkeypatch, kv_transfer_config):
    """LLMEngine._start up to its core manager, which records and then fails;
    `close` runs as `__init__` runs it on a failed start. Returns the events."""
    from types import SimpleNamespace

    from atom.kv_transfer.offload.mp import owned_server as mod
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

        def close(self):  # pragma: no cover - never constructed
            pass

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


def test_the_engine_starts_its_server_before_its_workers(monkeypatch, fake_bin):
    events, engine = _engine_start(monkeypatch, _cfg(fake_bin, 5555, True))
    assert events == ["server start", "core manager", "server stop"]
    assert engine.owned_lmcache_server is None


def test_an_engine_without_kv_transfer_starts_no_server(monkeypatch):
    events, engine = _engine_start(monkeypatch, {})
    assert events == ["core manager"]
    assert not hasattr(engine, "owned_lmcache_server")
