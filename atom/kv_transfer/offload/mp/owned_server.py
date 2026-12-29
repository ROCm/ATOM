# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""An LMCache MP server that lives exactly as long as the engine that uses it.

The standalone ``lmcache server`` maps every registered KV pool over GPU IPC.
An engine that exits cleanly unregisters (`LMCacheMPWorker.close`), but one
that is killed (OOM, SIGKILL) cannot, and the server then holds that engine's
whole KV pool until its worker reaper expires the instance -- or forever, when
the reaper never fires. The next engine started on the same GPUs finds the
memory taken (``InsufficientPoolBudget``).

Setting ``lmcache.mp.owned_server`` (in ``kv_connector_extra_config`` /
``ATOM_KV_OFFLOAD_EXTRA_CONFIG``) makes the engine start its own server
instead of connecting to one started beside it:

* the server is a child of the engine's front process, started before any
  worker registers and stopped when the engine closes or that process exits
  (``atexit``);
* the kernel kills it if that process dies without running ``atexit``
  (``PR_SET_PDEATHSIG``). The signal follows the thread that started the
  server, so a daemon thread of its own starts it and waits for it for as long
  as it runs, and logs an error with its exit code if it exits on its own;
* it runs in a session of its own, so a Ctrl-C at the terminal reaches the
  engine alone, which then stops it; `stop` signals its whole process group;
* the MP port and LMCache's HTTP port (``--http-port``, default 8080) must
  both be free when the engine starts: a server already listening is refused
  rather than reused, because it may hold a previous engine's pool;
* the engine reserves both ports for its lifetime (abstract unix sockets named
  after them, which the kernel frees when the engine dies), so a second engine
  starting on either port fails instead of adopting the first one's server;
* the server counts as up only once both ports have a listener that is a
  socket of the child (or its descendants): a listener anyone else opened
  during startup fails the start (fail-closed) rather than being taken for
  ours, and a server that cannot open one of them never counts as up.

The value is the extra ``lmcache server`` arguments, one shell-quoted string
or a list of strings. They must size the host tier, which LMCache requires:
``--l1-size-gb`` and ``--eviction-policy`` (or ``--l1-manager``), e.g.
``"--l1-size-gb 64 --eviction-policy LRU"``. ``--host``/``--port`` come from
``lmcache.mp.host`` / ``lmcache.mp.port``, which must be loopback.
``lmcache.mp.owned_server_bin`` replaces the ``lmcache`` executable on PATH,
``lmcache.mp.owned_server_log`` names a file for the server's output and
``lmcache.mp.owned_server_timeout`` bounds its startup (seconds, default 300).
The host tier dies with the engine: a restarted engine starts with an empty
tier. Only `LLMEngine` reads the setting; under the vLLM plugin, start the
server by hand.
"""

from __future__ import annotations

import ast
import atexit
import ctypes
import json
import logging
import math
import os
import queue
import shlex
import shutil
import signal
import socket
import subprocess
import threading
import time
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

logger = logging.getLogger("atom")

OWNED_SERVER_KEY = "lmcache.mp.owned_server"
EXAMPLE_ARGS = "--l1-size-gb 64 --eviction-policy LRU"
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
    kv = kv_transfer_config
    if isinstance(kv, str):
        # Parsed as Config parses it: JSON, then a Python literal.
        try:
            kv = json.loads(kv)
        except json.JSONDecodeError:
            try:
                kv = ast.literal_eval(kv)
            except (ValueError, SyntaxError):
                return None
    if not isinstance(kv, Mapping) or not kv:
        return None
    from atom.kv_transfer.offload.config import connector_extras

    for sub in kv.get("connectors") or [kv]:
        if isinstance(sub, Mapping) and _is_lmcache_mp(sub.get("kv_connector")):
            return connector_extras(sub)
    return None


def _flag_value(args: list[str], flag: str) -> str | None:
    for i, arg in enumerate(args):
        if arg == flag and i + 1 < len(args):
            return args[i + 1]
        if arg.startswith(flag + "="):
            return arg.split("=", 1)[1]
    return None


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
    """This engine's claim on ``port``, held until `stop` closes it.

    An abstract unix socket: binding is atomic, the name lives in the network
    namespace the port does (so engines in containers sharing the host network
    see each other), and the kernel drops it when the engine dies however it
    dies. Non-inheritable, like every Python socket: the server never holds it.
    Keyed on the port alone, like the listener checks: 127.0.0.1 and ::1 on
    one port are still one port to them.
    """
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

    Read from the kernel's socket tables, not by a connect probe: connecting
    to a free port in the ephemeral range can pick that same port as its
    source and connect to itself, which reads as a listener that does not
    exist."""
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
    """None: nothing listens on ``port``; True: the listener is a socket of
    ``pid`` or a descendant; False: someone else's."""
    listeners = _listener_inodes(port)
    if not listeners:
        return None
    ours = set()
    for p in _process_tree(pid):
        ours |= _socket_inodes(p)
    return bool(listeners & ours)


def _die_with(parent: int):
    # Resolved here, in the parent: the child between fork and exec only calls.
    prctl = ctypes.CDLL(None, use_errno=True).prctl
    getppid, exit_now, sigkill = os.getppid, os._exit, int(signal.SIGKILL)

    def preexec() -> None:
        # Runs in the child between fork and exec: SIGKILL it when the thread
        # that forked it dies, however that happens.
        prctl(_PR_SET_PDEATHSIG, sigkill, 0, 0, 0)
        # The parent may already be gone (the signal would never come). Not
        # `getppid() == 1`: the engine itself is PID 1 in a bare container.
        if getppid() != parent:
            exit_now(1)

    return preexec


class OwnedLMCacheServer:
    """A running `lmcache server` child; `stop` is idempotent."""

    def __init__(self, cmd, host, port, http_port, log, reservations) -> None:
        self.host = host
        self.port = port
        self.http_port = http_port
        self._log = log
        self._reservations = reservations
        self._stopping = False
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
            if isinstance(result, subprocess.Popen):
                self.proc = result
                self.stop()
            raise
        if isinstance(result, BaseException):
            raise result
        self.proc: subprocess.Popen = result

    def _run(self, cmd, started) -> None:
        # The server's PR_SET_PDEATHSIG fires when this thread ends, and it
        # ends only once the server has: not with the engine thread that
        # started it.
        log = self._log
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT if log is not None else None,
                start_new_session=True,
                # The child only calls prctl and getppid, resolved before fork.
                preexec_fn=_die_with(os.getpid()),  # noqa: PLW1509
            )
        except BaseException as exc:  # noqa: BLE001
            started.put(exc)
            return
        started.put(proc)
        rc = proc.wait()
        if not self._stopping:
            logger.error(
                "owned LMCache MP server pid %d on %s:%d exited with rc %s; "
                "its engine can no longer offload KV",
                proc.pid,
                self.host,
                self.port,
                rc,
            )

    @property
    def pid(self) -> int:
        return self.proc.pid

    def _signal_group(self, sig: int) -> None:
        try:
            os.killpg(self.proc.pid, sig)  # a wrapper's server as well
        except ProcessLookupError:
            pass

    def stop(self) -> None:
        self._stopping = True
        proc = self.proc
        if proc.poll() is None:
            self._signal_group(signal.SIGTERM)
            try:
                proc.wait(_STOP_GRACE_S)
            except subprocess.TimeoutExpired:
                self._signal_group(signal.SIGKILL)
                proc.wait()
            logger.info(
                "owned LMCache MP server pid %d stopped (rc %s)",
                proc.pid,
                proc.returncode,
            )
        if self._log is not None:
            self._log.close()
            self._log = None
        for lock in self._reservations:
            lock.close()  # after the server is gone: the ports are free
        self._reservations = []


def start_owned_server(kv_transfer_config: Any) -> OwnedLMCacheServer | None:
    """Start this engine's own LMCache MP server when the config asks for one.

    Returns None when `lmcache.mp.owned_server` is unset or false.
    """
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
    log = open(log_path, "ab", buffering=0) if log_path else None  # noqa: SIM115
    logger.info("starting owned LMCache MP server: %s", shlex.join(cmd))
    try:
        server = OwnedLMCacheServer(cmd, host, port, http_port, log, reservations)
    except BaseException:
        if log is not None:
            log.close()
        raise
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
        if proc.poll() is not None:
            raise RuntimeError(
                f"owned LMCache MP server exited with rc {proc.returncode} before "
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
        if all(owners) and proc.poll() is None:
            return
        if time.monotonic() > deadline:
            raise TimeoutError(
                f"owned LMCache MP server did not listen on ports {ports[0]} and "
                f"{ports[1]} within {timeout:.0f}s"
            )
        time.sleep(0.5)
