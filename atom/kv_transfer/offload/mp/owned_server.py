# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""An LMCache MP server that lives exactly as long as the engine that uses it.

Set by ``lmcache.mp.owned_server``; the README in ``atom/kv_transfer/offload``
describes the setting, its keys and its lifetime guarantees.
"""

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
_CHECKED_FLAGS = (
    "--host",
    "--port",
    "--http-port",
    "--null-block-id",
    "--l1-size-gb",
    "--eviction-policy",
    "--l1-manager",
)
_LOOPBACK = ("localhost", "127.0.0.1", "::1")
_DEFAULT_HTTP_PORT = 8080
_PR_SET_PDEATHSIG = 1
_STOP_GRACE_S = 15.0


def _is_lmcache_mp(name: Any) -> bool:
    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

    try:
        return KVConnectorFactory.canonical_name(name) == "lmcache_mp"
    except ValueError:
        return False  # not a connector name: Config reports it


def _lmcache_mp_extras(kv_transfer_config: Any) -> Mapping[str, Any] | None:
    """The `lmcache_mp` connector's extras, alone or as a `multi` sub."""
    kv = kv_transfer_config  # as Config parsed it
    if not isinstance(kv, Mapping) or not kv:
        return None
    from atom.kv_transfer.offload.config import connector_extras

    for sub in kv.get("connectors") or [kv]:
        if isinstance(sub, Mapping) and _is_lmcache_mp(sub.get("kv_connector")):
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
    if isinstance(value, str) and value.strip():
        args = shlex.split(value)
    elif (
        isinstance(value, (list, tuple))
        and value
        and all(isinstance(v, str) for v in value)
    ):
        args = list(value)
    else:
        raise TypeError(
            f"{OWNED_SERVER_KEY} takes the `lmcache server` arguments, one string "
            f"or a list of strings, e.g. {EXAMPLE_ARGS!r}; got {value!r}"
        )
    given = {a.split("=", 1)[0] for a in args}
    # argparse reads an unambiguous prefix as the full option; the engine
    # checks these by their full names only.
    short = sorted(
        g
        for g in given
        if g.startswith("--")
        and g not in _CHECKED_FLAGS
        and any(f.startswith(g) for f in _CHECKED_FLAGS)
    )
    if short:
        raise ValueError(
            f"{OWNED_SERVER_KEY}: spell out {', '.join(short)} in full; got {value!r}"
        )
    if given & {"--host", "--port"}:
        raise ValueError(
            f"{OWNED_SERVER_KEY}: --host/--port come from lmcache.mp.host/port"
        )
    missing = [f for f in ("--l1-size-gb", "--eviction-policy") if f not in given]
    if missing and "--l1-manager" not in given:
        raise ValueError(
            f"{OWNED_SERVER_KEY}: `lmcache server` needs {' and '.join(missing)} "
            f"to size its host tier, e.g. {EXAMPLE_ARGS!r}; got {value!r}"
        )
    if _flag_value(args, "--null-block-id") != "-1":
        # LMCache's default 0 is a real ATOM block: its KV would read as absent.
        raise ValueError(
            f"{OWNED_SERVER_KEY}: `lmcache server` needs --null-block-id -1, as "
            f"ATOM marks absent blocks, e.g. {EXAMPLE_ARGS!r}; got {value!r}"
        )
    return args


def _endpoint(extra: Mapping[str, Any]) -> tuple[str, int]:
    if extra.get("lmcache.mp.server_urls") is not None:
        raise ValueError(
            f"{OWNED_SERVER_KEY} takes lmcache.mp.host/port, not lmcache.mp.server_urls"
        )
    host = str(extra.get("lmcache.mp.host", "tcp://localhost")).strip()
    host = urlsplit(host if "://" in host else f"tcp://{host}").hostname or ""
    if host not in _LOOPBACK:
        raise ValueError(
            f"{OWNED_SERVER_KEY}: the engine owns a server on its own host only; "
            f"lmcache.mp.host must be loopback, got {host!r}"
        )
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
            f"{OWNED_SERVER_KEY}: --http-port must be in [1, 65535] and differ "
            f"from lmcache.mp.port, got {http_port}"
        )
    return http_port


def _startup_timeout(extra: Mapping[str, Any]) -> float:
    timeout = float(extra.get("lmcache.mp.owned_server_timeout", 300.0))
    if not (math.isfinite(timeout) and timeout > 0):
        raise ValueError(
            "lmcache.mp.owned_server_timeout must be a finite number of seconds "
            f"above 0, got {timeout!r}"
        )
    return timeout


def _reserve_port(port: int) -> socket.socket:
    """This engine's claim on ``port`` (any address), held until `stop`.

    An abstract unix socket: atomic, scoped to the port's network namespace,
    dropped by the kernel when the engine dies, and never inherited."""
    lock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        lock.bind(f"\0atom-lmcache-owned-server:{port}")
    except OSError as exc:
        lock.close()
        raise RuntimeError(
            f"{OWNED_SERVER_KEY}: port {port} is reserved by another engine's "
            "owned LMCache server; pick another lmcache.mp.port / --http-port"
        ) from exc
    return lock


def _listener_inodes(port: int) -> set[int]:
    """Socket inodes LISTENing on ``port`` (any address), this netns.

    From the kernel's tables: a connect probe can connect to itself."""
    inodes: set[int] = set()
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(table) as f:
                rows = f.read().splitlines()[1:]
        except FileNotFoundError:
            continue
        for row in rows:
            cols = row.split()
            if (
                len(cols) > 9
                and cols[3] == "0A"
                and int(cols[1].rsplit(":", 1)[1], 16) == port
            ):
                inodes.add(int(cols[9]))
    return inodes


def _process_tree(pid: int) -> set[int]:
    """``pid`` and its live descendants."""
    children: dict[int, list[int]] = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat") as f:
                ppid = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            continue
        children.setdefault(ppid, []).append(int(entry))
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
    ours = set()
    for p in _process_tree(pid):
        ours |= _socket_inodes(p)
    return listeners <= ours


def _group_alive(pgid: int) -> bool:
    """Whether a process of group ``pgid`` still runs (zombies aside)."""
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat") as f:
                state, _ppid, pgrp = f.read().rsplit(")", 1)[1].split()[:3]
        except (OSError, ValueError):
            continue
        if state != "Z" and int(pgrp) == pgid:
            return True
    return False


# Servers this process started: a child of os.fork() drops its copies of
# their reservations and log (it never stops them), so a forked child that
# outlives the engine does not keep the ports reserved.
_SERVERS: weakref.WeakSet[OwnedLMCacheServer] = weakref.WeakSet()


def _after_fork_in_child() -> None:
    for server in list(_SERVERS):
        server._drop_inherited()


os.register_at_fork(after_in_child=_after_fork_in_child)


# The server's first image: SIGKILL it when the thread that started it dies
# (PR_SET_PDEATHSIG, kept across exec), quit if the engine is already gone (not
# `getppid() == 1`: the engine is PID 1 in a bare container), then exec it.
_DIE_WITH_PARENT = (
    "import ctypes, os, sys; "
    f"ctypes.CDLL(None).prctl({_PR_SET_PDEATHSIG}, {int(signal.SIGKILL)}, 0, 0, 0); "
    "os.getppid() == int(sys.argv[1]) or os._exit(1); "
    "os.execvp(sys.argv[2], sys.argv[2:])"
)


class OwnedLMCacheServer:
    """A running `lmcache server` child; `stop` is idempotent."""

    def __init__(self, cmd, host, port, http_port, log, reservations) -> None:
        self.host = host
        self.port = port
        self.http_port = http_port
        self._log = log
        self._reservations = reservations
        self._stopping = False
        self._stopped = False
        # A child of os.fork() inherits this object (and the atexit hook) but
        # not the server: it must leave the server to its parent.
        self._owner = os.getpid()
        _SERVERS.add(self)
        # This object owns `log`: a start that fails here closes it, once.
        result = None
        try:
            started: queue.SimpleQueue = queue.SimpleQueue()
            self._watcher = threading.Thread(
                target=self._run,
                args=(cmd, started),
                name=f"lmcache-owned-server-{port}",
                daemon=True,
            )
            self._watcher.start()
            try:
                result = started.get()
            except BaseException:
                result = started.get()  # the thread answers at once
                raise
            if isinstance(result, BaseException):
                raise result
            if result is None:
                raise RuntimeError(f"{OWNED_SERVER_KEY}: the server failed to start")
        except BaseException:
            if result is None or isinstance(result, BaseException):
                self._close_log()  # no child
            else:
                self.proc = result
                self.stop()  # the log with it
            raise
        self.proc: subprocess.Popen = result

    def _run(self, cmd, started) -> None:
        # The server's PR_SET_PDEATHSIG fires when this thread ends, and it
        # ends only once the server has: not with the engine thread that
        # started it.
        log = self._log
        result = None  # anything else is logged by the thread's excepthook
        try:
            result = proc = subprocess.Popen(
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
            # Exited, not reaped: its pid, which is its group's id, stays
            # ours until `stop` has ended the group and reaps it.
            os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT)
        except ChildProcessError:
            pass  # `stop` reaped it
        if not self._stopping:
            logger.error(
                "owned LMCache MP server pid %d on %s:%d exited with rc %s; "
                "its engine can no longer offload KV",
                proc.pid,
                self.host,
                self.port,
                self.exit_status(),
            )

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

    def _drop_inherited(self) -> None:
        """In a child of os.fork(): close this process's copies only."""
        if os.getpid() == self._owner:
            return
        self._close_log()
        for lock in self._reservations:
            lock.close()
        self._reservations = []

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
        # The group, not only the child: a wrapper's server outlives a
        # wrapper that SIGTERM ends. Safe by number only while the child is
        # unreaped (`exit_status`).
        return self.exit_status() is None or _group_alive(self.proc.pid)

    def stop(self) -> None:
        if os.getpid() != self._owner or self._stopped:
            return
        self._stopping = True
        proc = self.proc
        if self._running():
            self._signal_group(signal.SIGTERM)
            deadline = time.monotonic() + _STOP_GRACE_S
            while self._running() and time.monotonic() < deadline:
                time.sleep(0.05)
            if self._running():
                self._signal_group(signal.SIGKILL)
                deadline = time.monotonic() + _STOP_GRACE_S
                while self._running() and time.monotonic() < deadline:
                    time.sleep(0.05)  # only the kernel's teardown left
            logger.info(
                "owned LMCache MP server pid %d stopped (rc %s)",
                proc.pid,
                self.exit_status(),
            )
        proc.wait()  # the group is gone: its id may now be reused
        self._stopped = True  # an interrupted stop leaves atexit to retry
        atexit.unregister(self.stop)
        self._close_log()
        for lock in self._reservations:
            lock.close()  # after the server is gone: the ports are free
        self._reservations = []


def start_owned_server(kv_transfer_config: Any) -> OwnedLMCacheServer | None:
    """This engine's own LMCache MP server, or None when not configured."""
    extra = _lmcache_mp_extras(kv_transfer_config)
    if not extra:
        return None
    value = extra.get(OWNED_SERVER_KEY)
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


def _start(
    extra, args, host, port, http_port, timeout, reservations
) -> OwnedLMCacheServer:
    for p in (port, http_port):
        if _listener_inodes(p):
            raise RuntimeError(
                f"{OWNED_SERVER_KEY}: port {p} already has a listener. An "
                "engine-owned LMCache server must start fresh (a running one may "
                "still hold a previous engine's KV pool); stop it or pick another "
                "lmcache.mp.port / --http-port"
            )
    binary = str(extra.get("lmcache.mp.owned_server_bin", "") or "") or shutil.which(
        "lmcache"
    )
    if not binary:
        raise FileNotFoundError(f"{OWNED_SERVER_KEY}: no `lmcache` executable on PATH")
    cmd = [*shlex.split(binary), "server", "--host", host, "--port", str(port), *args]
    log_path = extra.get("lmcache.mp.owned_server_log")
    logger.info("starting owned LMCache MP server: %s", shlex.join(cmd))
    log = None
    if log_path:
        log = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    # It owns `log` from here, and closes it if it fails to start.
    server = OwnedLMCacheServer(cmd, host, port, http_port, log, reservations)
    atexit.register(server.stop)
    try:
        _wait_ready(server, timeout, log_path)
    except BaseException:
        # Ctrl-C included: no server is left behind that nothing stops.
        server.stop()
        raise
    logger.info(
        "owned LMCache MP server pid %d listening on %s:%d (HTTP %d)",
        server.pid,
        host,
        port,
        http_port,
    )
    return server


def _wait_ready(server: OwnedLMCacheServer, timeout: float, log_path) -> None:
    """Until both ports listen on sockets of our child (fail-closed)."""
    proc, ports = server.proc, (server.port, server.http_port)
    deadline = time.monotonic() + timeout
    while True:
        rc = server.exit_status()
        if rc is not None:
            raise RuntimeError(
                f"owned LMCache MP server exited with rc {rc} before "
                f"listening on ports {ports[0]} and {ports[1]}"
                + (f" (log {log_path})" if log_path else "")
            )
        owners = [_listener_owner(p, proc.pid) for p in ports]
        if False in owners:
            raise RuntimeError(
                f"{OWNED_SERVER_KEY}: the listener on port "
                f"{ports[owners.index(False)]} belongs to another process, not "
                "the owned LMCache server; refusing it"
            )
        if all(owners) and server.exit_status() is None:
            return
        if time.monotonic() > deadline:
            raise TimeoutError(
                f"owned LMCache MP server did not listen on ports {ports[0]} and "
                f"{ports[1]} within {timeout:.0f}s"
            )
        time.sleep(0.5)
