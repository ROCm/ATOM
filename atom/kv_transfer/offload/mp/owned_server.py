# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""An LMCache MP server that lives exactly as long as the engine that uses it.

The standalone ``lmcache server`` maps every registered KV pool over GPU IPC.
An engine that exits cleanly unregisters (`LMCacheMPWorker.close`), but one
that is killed (``docker rm -f``, OOM, SIGKILL) cannot, and the server then
holds that engine's whole KV pool until its worker reaper expires the
instance -- or forever, when the reaper never fires. The next engine started on
the same GPUs finds the memory taken (``InsufficientPoolBudget``).

Setting ``lmcache.mp.owned_server`` (in ``kv_connector_extra_config`` /
``ATOM_KV_OFFLOAD_EXTRA_CONFIG``) makes the engine start its own server
instead of connecting to one started beside it:

* the server is a child of the engine's front process, started before any
  worker registers and stopped when that process exits (``atexit``);
* the kernel kills it if that process dies without running ``atexit``
  (``PR_SET_PDEATHSIG``), so no path leaves a server holding a dead engine's
  memory;
* the port must be free when the engine starts: a server already listening is
  refused rather than reused, because it may hold a previous engine's pool.

The value is the extra ``lmcache server`` arguments, a list of strings or one
shell-quoted string (``--host``/``--port`` come from ``lmcache.mp.host`` /
``lmcache.mp.port``, which must be loopback). ``lmcache.mp.owned_server_log``
names a file for its output and ``lmcache.mp.owned_server_timeout`` bounds
its startup (seconds, default 300). The host tier dies with the engine: a
restarted engine starts with an empty tier.
"""

from __future__ import annotations

import ast
import atexit
import ctypes
import json
import logging
import os
import shlex
import shutil
import signal
import socket
import subprocess
import time
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

logger = logging.getLogger("atom")

OWNED_SERVER_KEY = "lmcache.mp.owned_server"
_LOOPBACK = ("localhost", "127.0.0.1", "::1")
_PR_SET_PDEATHSIG = 1
_STOP_GRACE_S = 15.0


def _lmcache_mp_extras(kv_transfer_config: Any) -> Mapping[str, Any] | None:
    """The `lmcache_mp` connector's extras, alone or as a `multi` sub."""
    kv = kv_transfer_config
    if isinstance(kv, str):
        # Called for every engine: a config without lmcache_mp (or one only
        # Config's own JSON-then-literal_eval parse accepts) is not ours.
        if "lmcache_mp" not in kv:
            return None
        try:
            kv = json.loads(kv)
        except json.JSONDecodeError:
            try:
                kv = ast.literal_eval(kv)
            except (ValueError, SyntaxError):
                return None
    if not isinstance(kv, Mapping) or not kv:
        return None
    subs = kv.get("connectors") or [kv]
    for sub in subs:
        if isinstance(sub, Mapping) and sub.get("kv_connector") == "lmcache_mp":
            extra = sub.get("kv_connector_extra_config", {}) or {}
            if not isinstance(extra, Mapping):
                raise ValueError("kv_connector_extra_config must be a JSON object")
            return extra
    return None


def _server_args(value: Any) -> list[str]:
    if value is True:
        return []
    if isinstance(value, str):
        return shlex.split(value)
    if isinstance(value, (list, tuple)) and all(isinstance(v, str) for v in value):
        return list(value)
    raise TypeError(
        f"{OWNED_SERVER_KEY} must be true, a list of strings or one string of "
        f"lmcache server arguments, got {value!r}"
    )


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


def _listening(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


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

    def __init__(self, proc: subprocess.Popen, host: str, port: int, log) -> None:
        self.proc = proc
        self.host = host
        self.port = port
        self._log = log

    @property
    def pid(self) -> int:
        return self.proc.pid

    def stop(self) -> None:
        proc = self.proc
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(_STOP_GRACE_S)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            logger.info(
                "owned LMCache MP server pid %d stopped (rc %s)", proc.pid, proc.returncode
            )
        if self._log is not None:
            self._log.close()
            self._log = None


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
    if any(a in ("--host", "--port") or a.startswith(("--host=", "--port=")) for a in args):
        raise ValueError(
            f"{OWNED_SERVER_KEY}: --host/--port come from lmcache.mp.host/port"
        )
    host, port = _endpoint(extra)
    if _listening(host, port):
        raise RuntimeError(
            f"{OWNED_SERVER_KEY}: {host}:{port} already has a listener. An "
            "engine-owned LMCache server must start fresh (a running one may "
            "still hold a previous engine's KV pool); stop it or pick another "
            "lmcache.mp.port"
        )
    binary = str(extra.get("lmcache.mp.owned_server_bin", "") or "") or shutil.which(
        "lmcache"
    )
    if not binary:
        raise FileNotFoundError(f"{OWNED_SERVER_KEY}: no `lmcache` executable on PATH")
    cmd = [*shlex.split(binary), "server", "--host", host, "--port", str(port), *args]
    log_path = extra.get("lmcache.mp.owned_server_log")
    log = open(log_path, "ab", buffering=0) if log_path else None  # noqa: SIM115
    timeout = float(extra.get("lmcache.mp.owned_server_timeout", 300.0))
    logger.info("starting owned LMCache MP server: %s", shlex.join(cmd))
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT if log is not None else None,
            preexec_fn=_die_with(os.getpid()),
        )
    except BaseException:
        if log is not None:
            log.close()
        raise
    server = OwnedLMCacheServer(proc, host, port, log)
    atexit.register(server.stop)
    deadline = time.monotonic() + timeout
    while True:
        # A listener only counts while our child is alive: one that exited
        # (e.g. port lost to another process) must not be taken for ours.
        if proc.poll() is None and _listening(host, port) and proc.poll() is None:
            break
        if proc.poll() is not None:
            server.stop()
            raise RuntimeError(
                f"owned LMCache MP server exited with rc {proc.returncode} before "
                f"listening on {host}:{port}"
                + (f" (log {log_path})" if log_path else "")
            )
        if time.monotonic() > deadline:
            server.stop()
            raise TimeoutError(
                f"owned LMCache MP server did not listen on {host}:{port} "
                f"within {timeout:.0f}s"
            )
        time.sleep(0.5)
    logger.info("owned LMCache MP server pid %d listening on %s:%d", proc.pid, host, port)
    return server
