# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""``lmcache.mp.owned_server``: an LMCache MP server that lives exactly as long as
the engine that uses it (see the README in ``atom/kv_transfer/offload``)."""

from __future__ import annotations

import atexit
import logging
import math
import os
import queue
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import weakref
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

logger = logging.getLogger("atom")

OWNED_SERVER_KEY = "lmcache.mp.owned_server"
# The MP server command's arguments in atom/kv_transfer/offload/README.md.
EXAMPLE_ARGS = (
    "--chunk-size 256 --null-block-id -1 --separate-object-groups "
    "--supported-transfer-mode lmcache_driven --l1-size-gb 64 --eviction-policy LRU"
)
_SIZE_FLAGS = ("--l1-size-gb", "--eviction-policy")
_CHECKED_FLAGS = ("--host", "--port", "--http-port", "--null-block-id", "--l1-manager")
_CHECKED_FLAGS += _SIZE_FLAGS
_LOOPBACK = ("localhost", "127.0.0.1", "::1")
_DEFAULT_HTTP_PORT = 8080
_PR_SET_PDEATHSIG = 1
_STOP_GRACE_S = 15.0


def _lmcache_mp_extras(kv: Any) -> Mapping[str, Any] | None:
    """The `lmcache_mp` connector's extras, alone or as a `multi` sub."""
    if not isinstance(kv, Mapping) or not kv:
        return None
    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
    from atom.kv_transfer.offload.config import connector_extras

    for sub in kv.get("connectors") or [kv]:
        if not isinstance(sub, Mapping):
            continue
        try:
            name = KVConnectorFactory.canonical_name(sub.get("kv_connector"))
        except ValueError:
            continue  # not a connector name: Config reports it
        if name == "lmcache_mp":
            return connector_extras(sub)
    return None


def _flag_value(args: list[str], flag: str) -> str | None:
    """The value argparse gives ``flag``: its last occurrence."""
    value = None
    for i, arg in enumerate(args):
        if arg == flag and i + 1 < len(args):
            value = args[i + 1]
        elif arg.startswith(flag + "="):
            value = arg.split("=", 1)[1]
    return value


def _server_args(value: Any) -> list[str]:
    args = None
    if isinstance(value, str) and value.strip():
        args = shlex.split(value)
    elif isinstance(value, (list, tuple)) and all(isinstance(v, str) for v in value):
        args = list(value)
    if not args:
        raise TypeError(
            f"{OWNED_SERVER_KEY} takes `lmcache server` arguments, one string or a "
            f"list of strings, e.g. {EXAMPLE_ARGS!r}; got {value!r}"
        )
    bad = f"{OWNED_SERVER_KEY}: got {value!r}; "
    given = {a.split("=", 1)[0] for a in args}
    # argparse takes an unambiguous prefix as the option; we check full names only.
    short = sorted(
        g
        for g in given - set(_CHECKED_FLAGS)
        if g.startswith("--") and any(f.startswith(g) for f in _CHECKED_FLAGS)
    )
    if short:
        raise ValueError(bad + f"spell out {', '.join(short)} in full")
    if given & {"--host", "--port"}:
        raise ValueError(bad + "--host/--port come from lmcache.mp.host/port")
    missing = [f for f in _SIZE_FLAGS if f not in given]
    if missing and "--l1-manager" not in given:
        need = " and ".join(missing)
        raise ValueError(bad + f"needs {need} to size the host tier: {EXAMPLE_ARGS}")
    if _flag_value(args, "--null-block-id") != "-1":
        # LMCache's default 0 is a real ATOM block: its KV would read as absent.
        raise ValueError(bad + f"needs --null-block-id -1: {EXAMPLE_ARGS}")
    return args


def _endpoint(extra: Mapping[str, Any]) -> tuple[str, int]:
    if extra.get("lmcache.mp.server_urls") is not None:
        raise ValueError(f"{OWNED_SERVER_KEY}: set lmcache.mp.host, not server_urls")
    host = str(extra.get("lmcache.mp.host", "tcp://localhost")).strip()
    host = urlsplit(host if "://" in host else f"tcp://{host}").hostname or ""
    if host not in _LOOPBACK:
        raise ValueError(f"{OWNED_SERVER_KEY}: host {host!r} is not loopback")
    port = int(extra.get("lmcache.mp.port", 5555))
    if not 1 <= port <= 65535:
        raise ValueError("lmcache.mp.port must be in [1, 65535]")
    return ("127.0.0.1" if host == "localhost" else host), port


def _http_port(args: list[str], port: int) -> int:
    """The HTTP port LMCache opens beside the MP one."""
    value = _flag_value(args, "--http-port")
    http_port = _DEFAULT_HTTP_PORT if value is None else int(value)
    if not 1 <= http_port <= 65535 or http_port == port:
        raise ValueError(
            f"{OWNED_SERVER_KEY}: --http-port {http_port} is out of range or the MP port"
        )
    return http_port


def _startup_timeout(extra: Mapping[str, Any]) -> float:
    timeout = float(extra.get("lmcache.mp.owned_server_timeout", 300.0))
    if not (math.isfinite(timeout) and timeout > 0):
        raise ValueError(f"owned_server_timeout must be finite and > 0: {timeout!r}")
    return timeout


def _reserve_port(port: int) -> socket.socket:
    """This engine's claim on ``port`` (any address), held until `stop`: an abstract
    unix socket, atomic, per network namespace, never inherited, gone with us."""
    lock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        lock.bind(f"\0atom-lmcache-owned-server:{port}")
    except OSError as exc:
        lock.close()
        raise RuntimeError(
            f"{OWNED_SERVER_KEY}: port {port} is reserved by another engine's server"
        ) from exc
    return lock


def _listener_inodes(port: int) -> set[int]:
    """Socket inodes LISTENing on ``port`` (any address, this netns), from the
    kernel's tables: a connect probe can connect to itself."""
    inodes: set[int] = set()
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(table) as f:
                rows = f.read().splitlines()[1:]
        except FileNotFoundError:
            continue
        for cols in map(str.split, rows):
            if (
                len(cols) > 9
                and cols[3] == "0A"
                and int(cols[1].rsplit(":", 1)[1], 16) == port
            ):
                inodes.add(int(cols[9]))
    return inodes


def _proc_stats():
    """(pid, state, ppid, pgrp) of every process."""
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat") as f:
                state, ppid, pgrp = f.read().rsplit(")", 1)[1].split()[:3]
            yield int(entry), state, int(ppid), int(pgrp)
        except (OSError, ValueError):
            continue


def _process_tree(pid: int) -> set[int]:
    """``pid`` and its live descendants."""
    children: dict[int, list[int]] = {}
    for p, _state, ppid, _pgrp in _proc_stats():
        children.setdefault(ppid, []).append(p)
    tree, todo = set(), [pid]
    while todo:
        p = todo.pop()
        if p not in tree:
            tree.add(p)
            todo.extend(children.get(p, ()))
    return tree


def _socket_inodes(pid: int) -> set[int]:
    inodes: set[int] = set()
    try:
        fds = os.listdir(f"/proc/{pid}/fd")
    except OSError:
        return inodes
    for fd in fds:
        try:
            link = os.readlink(f"/proc/{pid}/fd/{fd}")
        except OSError:
            continue
        if link.startswith("socket:["):
            inodes.add(int(link[8:-1]))
    return inodes


def _listener_owner(port: int, pid: int) -> bool | None:
    """None: nothing listens on ``port``; True: every listener on it (any
    address) is a socket of ``pid`` or a descendant; False: one is not."""
    listeners = _listener_inodes(port)
    if not listeners:
        return None
    return listeners <= set().union(*map(_socket_inodes, _process_tree(pid)))


def _group_alive(pgid: int) -> bool:
    """Whether a process of group ``pgid`` still runs (zombies aside)."""
    return any(s != "Z" and g == pgid for _p, s, _pp, g in _proc_stats())


# A child of os.fork() drops its copies of these servers' reservations and log
# (it never stops them), so it does not keep the ports reserved.
_SERVERS: weakref.WeakSet[OwnedLMCacheServer] = weakref.WeakSet()


def _after_fork_in_child() -> None:
    for server in list(_SERVERS):
        server._drop_inherited()


os.register_at_fork(after_in_child=_after_fork_in_child)


# The server's first image: exit unless PR_SET_PDEATHSIG (kept across exec) will
# SIGKILL it when the thread that started it dies, or if the engine is already gone
# (not `getppid() == 1`: the engine is PID 1 in a bare container); then exec it.
_DIE_WITH_PARENT = (
    "import ctypes, os, sys; "
    f"ctypes.CDLL(None).prctl({_PR_SET_PDEATHSIG}, {int(signal.SIGKILL)}, 0, 0, 0) "
    "== 0 or os._exit(1); "
    "os.getppid() == int(sys.argv[1]) or os._exit(1); "
    "os.execvp(sys.argv[2], sys.argv[2:])"
)


class OwnedLMCacheServer:
    """A running `lmcache server` child; `stop` is idempotent."""

    def __init__(self, cmd, host, port, http_port, log, reservations) -> None:
        self.host, self.port, self.http_port = host, port, http_port
        self._log = log  # ours: a start that fails here closes it, once
        self._reservations = reservations
        self._stopping = self._stopped = False
        # A child of os.fork() inherits this object, not the server.
        self._owner = os.getpid()
        _SERVERS.add(self)
        self.proc: subprocess.Popen | None = None  # the watcher sets it, then answers
        try:
            started: queue.SimpleQueue = queue.SimpleQueue()
            self._watcher = threading.Thread(
                target=self._run,
                args=(cmd, started),
                name=f"lmcache-owned-server-{port}",
                daemon=True,
            )
            try:
                self._watcher.start()
                result = started.get()
            except BaseException:  # a started thread answers at once
                try:
                    if self.proc is None:
                        started.get(timeout=_STOP_GRACE_S)
                except queue.Empty:
                    pass  # it never started
                raise
            if isinstance(result, BaseException):
                raise result
            if self.proc is None:
                raise RuntimeError(f"{OWNED_SERVER_KEY}: the server failed to start")
            atexit.register(self.stop)
        except BaseException:
            if self.proc is None:
                self._close_log()  # no child
            else:
                self.stop()  # the log with it
            raise

    def _run(self, cmd, started) -> None:
        # The server's PR_SET_PDEATHSIG fires when this thread ends, and it ends
        # only once the server has: not with the engine thread that started it.
        log = self._log
        result = None  # anything else is logged by the thread's excepthook
        try:
            result = self.proc = proc = subprocess.Popen(
                [sys.executable, "-I", "-c", _DIE_WITH_PARENT, str(os.getpid()), *cmd],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT if log is not None else None,
                start_new_session=True,
            )
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            result = exc
            return
        finally:
            started.put(result)
        try:
            # Exited, not reaped: its pid, its group's id, stays ours until `stop`.
            os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT)
        except ChildProcessError:
            pass  # `stop` reaped it
        if not self._stopping:
            msg = "owned LMCache server pid %d (port %d) exited, rc %s: no KV offload"
            logger.error(msg, proc.pid, self.port, self.exit_status())

    @property
    def pid(self) -> int:
        return self.proc.pid

    def _signal_group(self, sig: int) -> None:
        try:
            os.killpg(self.proc.pid, sig)  # a wrapper's server as well
        except ProcessLookupError:
            pass

    def _close_log(self) -> None:
        if self._log is not None:
            os.close(self._log)
            self._log = None

    def _close_reservations(self) -> None:
        for lock in self._reservations:
            lock.close()
        self._reservations = []

    def _drop_inherited(self) -> None:
        """In a child of os.fork(): close this process's copies only."""
        if os.getpid() != self._owner:
            self._close_log()
            self._close_reservations()

    def exit_status(self) -> int | None:
        """The child's exit status once it has exited (negative: the signal),
        else None. Does not reap it: until `stop` does, its pid and so its
        group's id cannot pass to another process."""
        proc = self.proc
        if proc.returncode is not None:
            return proc.returncode
        try:
            info = os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        except ChildProcessError:
            return proc.poll()  # reaped elsewhere (SIGCHLD ignored, say)
        if info is None:
            return None
        return info.si_status if info.si_code == os.CLD_EXITED else -info.si_status

    def _running(self) -> bool:
        # The group too: a wrapper's server outlives a wrapper SIGTERM ends. Safe
        # by number only while the child is unreaped (`exit_status`).
        return self.exit_status() is None or _group_alive(self.proc.pid)

    def stop(self) -> None:
        if os.getpid() != self._owner or self._stopped:
            return
        self._stopping = True
        proc = self.proc
        if self._running():
            for sig in (signal.SIGTERM, signal.SIGKILL):
                self._signal_group(sig)
                deadline = time.monotonic() + _STOP_GRACE_S
                while self._running() and time.monotonic() < deadline:
                    time.sleep(0.05)
                if not self._running():
                    break
            rc = self.exit_status()
            logger.info("owned LMCache server pid %d stopped (rc %s)", proc.pid, rc)
        proc.wait()  # the group is gone: its id may now be reused
        self._stopped = True  # an interrupted stop leaves atexit to retry
        atexit.unregister(self.stop)
        self._close_log()
        self._close_reservations()  # after the server is gone: the ports are free


def start_owned_server(kv_transfer_config: Any) -> OwnedLMCacheServer | None:
    """This engine's own LMCache MP server, or None when not configured."""
    extra = _lmcache_mp_extras(kv_transfer_config)
    value = extra.get(OWNED_SERVER_KEY) if extra else None
    if value is None or value is False:
        return None
    args = _server_args(value)
    host, port = _endpoint(extra)
    http_port = _http_port(args, port)
    timeout = _startup_timeout(extra)
    reservations: list[socket.socket] = []
    try:
        for p in (port, http_port):
            reservations.append(_reserve_port(p))
        return _start(extra, args, host, port, http_port, timeout, reservations)
    except BaseException:
        for lock in reservations:
            lock.close()
        raise


def _start(extra, args, host, port, http_port, timeout, reservations):
    for p in (port, http_port):
        if _listener_inodes(p):
            # Start fresh: a running server may hold a previous engine's KV pool.
            raise RuntimeError(f"{OWNED_SERVER_KEY}: port {p} already has a listener")
    override = extra.get("lmcache.mp.owned_server_bin")  # a command: split it
    exe = shlex.split(str(override)) if override else [shutil.which("lmcache")]
    if not exe or not exe[0]:
        raise FileNotFoundError(f"{OWNED_SERVER_KEY}: no `lmcache` executable on PATH")
    cmd = [*exe, "server", "--host", host, "--port", str(port), *args]
    log_path = extra.get("lmcache.mp.owned_server_log")
    logger.info("starting owned LMCache MP server: %s", shlex.join(cmd))
    log = None
    if log_path:
        log = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    server = None  # it owns `log` from here, and closes it if it fails to start
    try:  # Ctrl-C included: leave no server that nothing stops
        server = OwnedLMCacheServer(cmd, host, port, http_port, log, reservations)
        _wait_ready(server, timeout, log_path)
    except BaseException:
        if server is not None:
            server.stop()
        raise
    msg = "owned LMCache MP server pid %d listening on %s:%d (HTTP %d)"
    logger.info(msg, server.pid, host, port, http_port)
    return server


def _wait_ready(server: OwnedLMCacheServer, timeout: float, log_path) -> None:
    """Until both ports listen on sockets of our child (fail-closed)."""
    ports = (server.port, server.http_port)
    where = f"ports {ports[0]} and {ports[1]}"
    deadline = time.monotonic() + timeout
    while True:
        if (rc := server.exit_status()) is not None:
            log = f" (log {log_path})" if log_path else ""
            raise RuntimeError(
                f"owned LMCache server exited with rc {rc} before {where}{log}"
            )
        owners = [_listener_owner(p, server.pid) for p in ports]
        if False in owners:
            p = ports[owners.index(False)]
            raise RuntimeError(f"port {p}'s listener belongs to another process")
        if all(owners) and server.exit_status() is None:
            return
        if time.monotonic() > deadline:
            raise TimeoutError(f"owned server not on {where} within {timeout:.0f}s")
        time.sleep(0.5)
