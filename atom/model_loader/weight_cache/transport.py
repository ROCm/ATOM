# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The daemon's Unix socket (one, in its main process) and the server on it,
each GPU's lock and state file, and what holds a GPU's weights behind the
server."""

from __future__ import annotations

import contextlib
import errno
import fcntl
import glob
import hashlib
import json
import os
import pickle
import queue
import socket
import stat
import struct
import threading
import time
from typing import Any

import torch

from atom.model_loader.weight_cache.key import _diff_key
from atom.model_loader.weight_cache.values import (
    _TAG,
    _checksums,
    logger,
    release_checksum_buffers,
)

_MAX_MESSAGE = 1 << 30
# The messages' version, in every request: a server and a daemon of different
# versions do not use each other.
PROTOCOL = 3
# A server answers `stop` once nothing of it runs on the weights: a forward
# step at most, and what its engines take to hear of it. A launch that stops
# its servers itself (`_Server.stopped_by_launch`) says so within it too.
_NOTICE_TIMEOUT_S = 600
# Sockets, locks and daemon logs. One place whatever shell a server or
# `shutdown` runs in, and one that outlives a login: not $XDG_RUNTIME_DIR, which some
# shells lack and which goes at logout while the daemon stays. Not /dev/shm:
# containers started with --ipc=host share it (and are all root), and IPC
# handles do not cross containers anyway.
_DIR = f"/tmp/atom_weight_cache_{os.getuid()}"


def socket_dir() -> str:
    d = _DIR
    os.makedirs(d, mode=0o700, exist_ok=True)
    st = os.lstat(d)
    if stat.S_ISLNK(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise PermissionError(
            f"{d} must be a directory of uid {os.getuid()} that only it can access (mode 700)"
        )
    return d


def gpu_identity(device: torch.device) -> str:
    p = torch.cuda.get_device_properties(device)
    return f"{p.uuid}|{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}"


def gpu_path(identity: str) -> str:
    """A GPU's name here (``identity``: gpu_identity's): the daemon rank that
    holds it has its lock (.lock) and state (.state) under it. The state
    names the daemon's socket; no socket is at this path."""
    gid = hashlib.sha256(identity.encode()).hexdigest()[:16]
    # ".sock": the name a daemon with a socket per GPU locked, so one of
    # those is still seen holding the GPU.
    return os.path.join(socket_dir(), f"gpu_{gid}.sock")


def daemon_socket(pid: int) -> str:
    """The socket of the daemon whose main process is ``pid``."""
    return os.path.join(socket_dir(), f"daemon_{pid}.sock")


def daemon_files() -> list[tuple[int, str]]:
    """(main pid, path) of every daemon's socket here, by the name
    `daemon_socket` gives it."""
    found = []
    head, _, tail = os.path.basename(daemon_socket(0)).partition("0")
    for path in glob.glob(daemon_socket("*")):
        pid = os.path.basename(path)[len(head) :].removesuffix(tail)
        if pid.isdigit():
            found.append((int(pid), path))
    return found


def identity_bdf(identity: str) -> str:
    """The PCI address of the GPU ``identity`` names (gpu_identity), as sysfs
    spells it."""
    return identity.rsplit("|", 1)[-1] + ".0"


def _send(sock: socket.socket, obj: Any) -> None:
    _send_bytes(sock, pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))


def _send_bytes(sock: socket.socket, data: bytes) -> None:
    sock.sendall(struct.pack("<Q", len(data)) + data)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(n - len(buf), 1 << 20))
        if not chunk:
            raise ConnectionError("weight cache peer closed the connection")
        buf += chunk
    return bytes(buf)


def _recv(sock: socket.socket, limit: int = _MAX_MESSAGE) -> Any:
    (n,) = struct.unpack("<Q", _recv_exact(sock, 8))
    if n > limit:
        raise ConnectionError(f"weight cache message of {n} bytes refused")
    return pickle.loads(_recv_exact(sock, n))


def _connect(path: str, timeout: float = 30) -> socket.socket:
    """A connection to the daemon whose rank holds the GPU at ``path``."""
    main = (daemon_state(path) or {}).get("socket")
    if main is None:
        raise FileNotFoundError(f"no daemon socket is named for {path}")
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.settimeout(timeout)
        sock.connect(main)
    except BaseException:
        sock.close()
        raise
    return sock


def _answered(ask):
    """``ask()``: a connection to a daemon and what it answered there. Asked
    again while that is one of these: its ranks have not all taken their
    GPUs yet (they do in seconds), the launch that had its weights is going
    (so are its ranks), or a load is writing them (as long as a load takes)."""
    t0, said = time.monotonic(), False
    while True:
        conn, reply = ask()
        soon = reply.get("starting") or reply.get("leaving")
        wait = 900 if reply.get("changing") else 60 * bool(soon)
        if time.monotonic() - t0 >= wait:
            return conn, reply
        conn.close()
        if not said and (reply.get("changing") or reply.get("leaving")):
            what = "is loading" if reply.get("changing") else "has a launch that leaves"
            logger.info(f"{_TAG} the weight cache daemon {what}: waiting for it")
            said = True
        time.sleep(0.5)


def _ping(path: str, timeout: float = 10) -> dict:
    """What the daemon says of the GPU at ``path``."""
    with _connect(path, timeout) as sock:
        _send(sock, {"cmd": "ping", "v": PROTOCOL})
        reply = _recv(sock)
    gpu = os.path.basename(path)
    return {
        **reply,
        "clients": reply.get("clients", {}).get(gpu, 0),
        "poisoned": reply.get("poisoned", {}).get(gpu, 0),
    }


def running_daemons() -> list[str]:
    """The GPUs a daemon here holds, by name (gpu_path)."""
    locks = sorted(glob.glob(os.path.join(socket_dir(), "gpu_*.sock.lock")))
    return [p for p in (lock[: -len(".lock")] for lock in locks) if daemon_alive(p)]


def daemon_alive(path: str) -> bool:
    """Whether a daemon (loading or serving) holds this GPU's lock."""
    try:
        fd = os.open(path + ".lock", os.O_RDONLY)
    except FileNotFoundError:
        return False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except OSError as e:
            if e.errno in (errno.EAGAIN, errno.EACCES):
                return True
            raise
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    finally:
        os.close(fd)


def daemon_state(path: str) -> dict | None:
    try:
        with open(path + ".state") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


class _DaemonLock:
    """Held for the daemon process's lifetime, from before loading starts."""

    def __init__(self, path: str, **info):
        self.path = path
        self.fd = os.open(path + ".lock", os.O_CREAT | os.O_RDWR, 0o600)
        deadline = time.monotonic() + 10
        while True:
            try:
                fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as e:
                if e.errno not in (errno.EAGAIN, errno.EACCES):
                    raise
                if time.monotonic() > deadline:  # clients probe with brief shared locks
                    os.close(self.fd)
                    raise RuntimeError(
                        f"another weight cache daemon holds this GPU ({path}.lock)"
                    ) from None
                time.sleep(0.2)
        # Read by `status` and by servers that stop this daemon.
        self.info = {"pid": os.getpid(), "started": time.time(), **info}
        self.set_state("loading")

    def set_state(self, state: str, **info) -> None:
        self.info.update(info, state=state, since=time.time())
        tmp = f"{self.path}.state.{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(self.info, f)
        os.replace(tmp, self.path + ".state")

    def release(self) -> None:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(self.path + ".state")
        with contextlib.suppress(OSError):
            fcntl.flock(self.fd, fcntl.LOCK_UN)
            os.close(self.fd)


def _at_or_below(place: str, root: str) -> bool:
    """Whether a place of an export's plan is ``root`` or lies below it."""
    return place == root or place.startswith((root + ".", root + "::"))


class _Holder:
    """One GPU's weights, in the rank process that loaded them: gives the
    payload to the daemon's main process, which serves it (_Server).

    A connected server could write into the shared storages, so they are
    checked against their export checksums before a hand-out: in the
    background once the last server has gone, on the spot if another one is
    still connected. A server that moves experts in them (EPLB) says which
    layers (``places``: the storages each place of the plan lies in): those
    are taken as it leaves them, and `differs` tells what is not as the load
    left it."""

    def __init__(self, conn, payload: dict, views: dict, label: str, lock, places):
        self.conn, self.label = conn, label
        self.lock = lock  # this GPU's (_DaemonLock): its state names the model
        self._payload_bytes = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
        self.views = views
        self._places = places
        self._unknown: set = set()  # places a server named that are none of them
        t0 = time.perf_counter()
        self.checksums = dict(zip(views, _checksums(views.values())))
        # As the load left them; `checksums` follow where experts have moved.
        self.loaded = dict(self.checksums)
        self.moving: dict = {}  # layers a server is moving experts of: their storages
        self.moved: set = set()  # storages whose experts moved since `checksums`
        self._release_checksum_memory()
        logger.info(
            f"{_TAG} {label}: checksummed {len(views)} shared storages in {time.perf_counter() - t0:.2f}s"
        )
        self.poisoned: list[int] = []
        self._check_lock = threading.Lock()
        self._lock = threading.Lock()  # guards the fields below
        self.clients = 0  # servers that have these weights now
        self.connects = 0  # hand-outs so far
        self.checked = 0  # hand-outs the last clean check covered

    def serve(self, stopped) -> None:
        """Answer the main process until ``stopped()``, or until it has gone."""
        while not stopped():
            try:
                if not self.conn.poll(1.0):
                    continue
                request = self.conn.recv()
            except (EOFError, OSError):
                return
            if request == "get":
                self.conn.send(self._hand_out())
            elif request == "gone":
                self._connected(-1)
            elif request == "poisoned":
                self.conn.send(len(self.poisoned))
            elif request == "payload":
                self.conn.send(self._payload_bytes)
            elif request == "writing":
                # A load writes into the storages from here on: nobody gets
                # them unless it finishes (_filled).
                with self._check_lock:
                    self.poisoned = list(self.views)
            elif request == "differs":
                self.conn.send(self._differs())
            elif request[0] == "bytes":  # of these storages (None: of all)
                at = self.views if request[1] is None else request[1]
                views = (self.views[k] for k in at if k in self.views)
                self.conn.send(sum(v.numel() * v.element_size() for v in views))
            elif request[0] == "storages":
                self.conn.send(self._storages(request[1]))
            elif request[0] == "places":  # of the plan, that lie in these storages
                at = set(request[1])
                self.conn.send({p for p, keys in self._places.items() if keys & at})
            elif request[0] == "moves":
                self._moves(request[1])
            elif request[0] == "filled":
                self.conn.send(self._filled(*request[1:]))

    def _storages(self, paths) -> set:
        """The storages what is at and below these places of the plan lies in."""
        return {
            k
            for place, keys in self._places.items()
            for p in paths
            if _at_or_below(place, p)
            for k in keys
            if k in self.views
        }

    def _moved_storages(self, place: str) -> set:
        """`_storages` of a place a server says it moves experts at. One that
        is none of the plan's is said, once: its storages go unfollowed, and
        the next hand-out finds them changed."""
        keys = self._storages([place])
        if not keys and place not in self._unknown:
            self._unknown.add(place)
            logger.error(
                f"{_TAG} {self.label}: a server moves experts at {place!r}, which "
                "is no place of the weights held here"
            )
        return keys

    def _sums(self, keys) -> dict:
        try:
            return dict(zip(keys, _checksums([self.views[k] for k in keys])))
        finally:
            self._release_checksum_memory()

    def _moves(self, said: dict) -> None:
        """A server rank says it is moving the experts of layers (``moving``:
        {layer: its place}), or has (``moved``). With ``initial`` they are
        where a load leaves them, replicas filled: as loaded, from here on."""
        with self._check_lock:
            for layer, place in said.get("moving", {}).items():
                self.moving[layer] = self._moved_storages(place)
            keys = set()
            for layer, place in said.get("moved", {}).items():
                keys |= self.moving.pop(layer, None) or self._moved_storages(place)
            self.moved |= keys
            if said.get("initial") and keys:
                now = self._sums(sorted(keys, key=str))
                self.checksums.update(now)
                self.loaded.update(now)
                self.moved -= keys

    def _differs(self) -> set:
        """The storages that are not as the load left them."""
        with self._check_lock:
            now = self._sums(list(self.views))
            for k in self.moved:  # where a server left them, as it said
                self.checksums[k] = now[k]
            self.moved.clear()
            return {k for k in now if now[k] != self.loaded[k]}

    def _filled(self, key: dict, model: str, wrote=None) -> list[str]:
        """A load wrote ``model``'s weights into the storages (``wrote``: only
        into those): serve them as they are now, under ``key``. Returns why
        not."""
        with self._check_lock:
            try:
                payload = pickle.loads(self._payload_bytes)
                payload["key"] = key
                self._payload_bytes = pickle.dumps(
                    payload, protocol=pickle.HIGHEST_PROTOCOL
                )
                keys = [k for k in self.views if wrote is None or k in wrote]
                now = self._sums(keys)
            except Exception as e:  # noqa: BLE001 - told to whoever asked
                return [f"{self.label}: {e!r}"]
            self.checksums.update(now)
            self.loaded.update(now)
            self.moved -= set(keys)
            self.moving = {
                layer: at for layer, at in self.moving.items() if not at <= set(keys)
            }
            self.poisoned = []
            # Not `checked`: a server that is connected may still write them.
            if wrote is not None:
                return []  # the same checkpoint: its state names it already
        self.lock.set_state("serving", model=model)
        logger.info(f"{_TAG} {self.label}: now holds {model}")
        return []

    def _hand_out(self) -> tuple[bool, bytes]:
        """(handed out, the payload or why not, as a client reads it)."""
        changed = self._check()
        if changed:
            logger.error(
                f"{_TAG} {self.label}: {len(changed)} shared storages changed since export "
                "(something wrote into the cached weights); refusing to serve them"
            )
            error = f"{len(changed)} of the daemon's shared storages changed since export; restart the daemon"
            return False, pickle.dumps({"error": error})
        self._connected(+1)
        return True, self._payload_bytes

    def _release_checksum_memory(self) -> None:
        release_checksum_buffers()
        with contextlib.suppress(Exception):
            torch.cuda.empty_cache()

    def _check(self) -> list[int]:
        """Storages that are not as the daemon last took them (its load, or
        where a server said it moved experts): bytes changed since (a client
        wrote into them), or of a layer a server was still moving experts of."""
        with self._check_lock:
            if self.poisoned:
                return self.poisoned
            with self._lock:
                if self.checked == self.connects:
                    return []  # nobody connected since the last clean check
                connects, connected = self.connects, self.clients
            device = next(iter(self.views.values())).device if self.views else None
            on_gpu = device is not None and device.type == "cuda"
            try:
                with torch.cuda.device(device) if on_gpu else contextlib.nullcontext():
                    now = _checksums(self.views.values())
            finally:
                self._release_checksum_memory()
            # Where a server moved experts and said so, they are as it left
            # them; a layer it was still moving is not whole.
            self.checksums.update(
                (k, d) for k, d in zip(self.views, now) if k in self.moved
            )
            self.moved.clear()
            torn = set().union(*self.moving.values())
            changed = [
                k
                for k, d in zip(self.views, now)
                if d != self.checksums[k] or k in torn
            ]
            if changed:
                self.poisoned = changed
            elif connected == 0:
                # Clean as of now for the clients that had gone.
                self.checked = connects
            return changed

    def _connected(self, delta: int) -> None:
        with self._lock:
            self.clients += delta
            if delta > 0:
                self.connects += 1
            last_gone = delta < 0 and self.clients == 0
        if last_gone:
            threading.Thread(
                target=self._check, name="weight-cache-check", daemon=True
            ).start()


class _Server:
    """The daemon's socket, in its main process: every server connects here,
    whichever GPU's weights it takes. Passes a GPU's requests to the rank
    process that holds it (_Holder), and knows whether the daemon is in use."""

    def __init__(self, path: str, label: str, ranks: int, moves: bool):
        self.path, self.label = path, label
        self.ranks = ranks  # the daemon's rank processes, once all have GPUs
        # Its launches move the experts they map (EPLB): one has them at a time.
        self.moves = moves
        self._lock = threading.Lock()  # guards the fields below
        # Where its ranks say the experts are: the layers each GPU's rank is
        # moving ({layer: its place in the model}), and each layer's place and
        # physical -> logical row as each GPU's rank last committed it.
        self.moving: dict[str, dict] = {}
        self.placed: dict = {}
        self._mains: set = set()  # launches whose main process attached
        # GPU name -> (the pipe to its rank process, one request at a time).
        self.holders: dict[str, tuple] = {}
        self.serving: set[str] = set()  # the GPUs whose rank has loaded
        self.keys: dict[str, dict] = {}  # GPU name -> its rank's launch key
        self.clients: dict[str, int] = {}  # connected servers, by GPU
        # Connections that use the daemon (a launch's main process, its
        # ranks), by launch.
        self.users: dict = {}
        # The connected main processes of launches, by connection: the launch,
        # whom to name, its answers to notices, whether its servers serve, why
        # they could not go on with weights rewritten under them, whether they
        # have a KV connector, and whether they are unfollowed (could not go
        # on at the last resume).
        self.launches: dict = {}
        self.stopped = False  # `stop`: the weights are not to be used
        # Set by the daemon that runs this server (run_daemon): the checkpoint
        # its weights are, and `load`'s and `restore`'s doing: (checkpoint,
        # only these storages by GPU, said) -> why not, (said) -> why not.
        self.model = None
        self.load = self.restore = None
        # And whether it is one node's of a launch across nodes, which stops
        # its servers itself (`_stops_itself`): one has them at a time.
        self.across = False
        # Why layers a launch left half-moved were not loaded again (_settle).
        self._torn: list[str] = []
        self._changing = threading.Lock()  # one stop, load or restore at a time
        # While it does a load for a launch that stops its servers itself (one
        # across nodes: `session._load_across`): (the launch, the connection
        # the load was asked on). This daemon tells that launch nothing then.
        self._stops_itself = None
        self.stopping = False
        self.held_by = None  # whoever is about to stop this daemon (_hold)
        self.holds = 0  # its connections
        self.idle_since = time.monotonic()
        # Listening before it appears under its name: a client that sees the
        # path can connect.
        tmp = f"{path}.{os.getpid()}.tmp"
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.bind(tmp)
        os.chmod(tmp, 0o600)
        self.sock.listen(64)
        os.replace(tmp, path)
        threading.Thread(
            target=self._accept, name="weight-cache-server", daemon=True
        ).start()

    def add(self, gpu: str, conn, key: dict) -> None:
        """A rank process holds ``gpu`` and answers on ``conn`` once it has
        loaded (`serves`); ``key``: what a launch's main process has for that
        rank if this daemon serves it."""
        with self._lock:
            self.holders[gpu] = (conn, threading.Lock())
            self.keys[gpu] = key
            self.clients.setdefault(gpu, 0)

    def serves(self, gpu: str) -> None:
        """The rank process that holds ``gpu`` has loaded: it answers now."""
        with self._lock:
            self.serving.add(gpu)

    def _users(self) -> int:
        """Connections that use the daemon."""
        return sum(self.users.values())

    def _use(self, launch, delta: int) -> None:
        self.users[launch] = self.users.get(launch, 0) + delta
        if not self._users():
            self.idle_since = time.monotonic()

    def _idle_for(self) -> float:
        busy = self._users() or self.held_by is not None
        return 0.0 if busy else time.monotonic() - self.idle_since

    def watch_idle(self, timeout_s: int, on_idle, all_serving) -> None:
        """Call ``on_idle`` after ``timeout_s`` without a server, counted from
        when every rank of the daemon serves (``all_serving``, an Event): its
        load is no idle time."""

        def watch():
            all_serving.wait()
            with self._lock:
                self.idle_since = time.monotonic()
            while True:
                time.sleep(min(30.0, timeout_s / 4))
                with self._lock:
                    if self.stopping:
                        return  # being stopped already
                    idle_for = self._idle_for()
                    # Stopped weights nobody has are of no use to keep.
                    unused = idle_for and self.stopped and not self._changing.locked()
                    if idle_for >= timeout_s or unused:
                        self.stopping = True  # no request is answered from here on
                        break
            logger.info(
                f"{_TAG} {self.label}: no server connected for {idle_for:.0f}s; "
                "stopping the daemon"
            )
            on_idle()

        threading.Thread(target=watch, name="weight-cache-idle", daemon=True).start()

    def close(self) -> None:
        with contextlib.suppress(OSError):
            self.sock.close()
        with contextlib.suppress(OSError):
            os.unlink(self.path)

    def _accept(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return  # closed
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _ask(self, gpu: str, request: str, wait_s: float = -1):
        """A rank process's answer; None: it is busy past ``wait_s``."""
        conn, lock = self.holders[gpu]
        if not lock.acquire(timeout=wait_s):
            return None
        try:
            conn.send(request)
            return conn.recv()
        finally:
            lock.release()

    def _tell(self, gpu: str, message: str) -> None:
        conn, lock = self.holders[gpu]
        with lock:
            conn.send(message)

    def _handle(self, conn: socket.socket):
        peer = "?"
        try:
            conn.settimeout(30)  # a request is small and sent at once
            req = _recv(conn, limit=1 << 20)
            conn.settimeout(None)
            peer = req.get("who", "?")
            if req.get("v") != PROTOCOL:
                _send(
                    conn,
                    {
                        "error": f"the daemon speaks version {PROTOCOL} of the weight "
                        f"cache messages, not {req.get('v')}: restart it"
                    },
                )
                return
            if req.get("cmd") == "ping":
                with self._lock:
                    clients, idle_s = dict(self.clients), self._idle_for()
                    # A rank that still loads answers nothing until it has.
                    gpus, stopped = sorted(self.serving), self.stopped
                    unfollowed = self.unfollowed
                poisoned = {}
                # One wait for all the ranks: a ping's caller gives it 5 to 10 s.
                until = time.monotonic() + 2
                for gpu in gpus:
                    with contextlib.suppress(Exception):
                        wait_s = max(0.0, until - time.monotonic())
                        poisoned[gpu] = self._ask(gpu, "poisoned", wait_s=wait_s) or 0
                _send(
                    conn,
                    {
                        "clients": clients,
                        "idle_s": idle_s,
                        "poisoned": poisoned,
                        "stopped": stopped,
                        "unfollowed": unfollowed,
                    },
                )
                return
            if req.get("cmd") == "hold":
                self._hold(conn, req["by"])
                return
            if req.get("cmd") in ("stop", "load", "restore"):
                self._change(conn, req)
                return
            gpu, launch = req.get("gpu"), req.get("launch")
            if req.get("cmd") not in ("get", "attach"):
                _send(conn, {"error": f"unknown command {req.get('cmd')!r}"})
                return
            attach = req.get("cmd") == "attach"
            with self._lock:
                unfit = self._unfit(req.get("keys") or {}) if attach else None
                known = attach or gpu in self.holders
                taken = self._taken(launch)
                closed = taken or self._closed()
                # A load ends: a launch it would serve asks again (_answered).
                waits = self._changing.locked() and not (
                    taken or unfit or self.stopping or self.held_by is not None
                )
                # Or the launch that has them is going: asked again shortly.
                leaving = bool(taken) and self._leaving(launch)
                if known and not closed and not unfit:
                    self._use(launch, +1)
                    if attach:
                        self._mains.add(launch)
                        self.launches[conn] = {
                            "launch": launch,
                            "peer": peer,
                            "replies": queue.Queue(),
                            "serves": False,
                            "rewrite": None,
                            "kv_connector": False,
                            "unfollowed": False,
                        }
            if not known:
                _send(conn, {"error": f"no rank of this daemon holds {gpu}"})
                return
            if closed:
                _send(conn, {"error": closed, "changing": waits, "leaving": leaving})
                return
            if unfit:
                _send(conn, {"fits": False, **unfit})
                return
            try:
                if attach:
                    self._attached(conn, peer)
                else:
                    self._serve(conn, gpu, peer)
            finally:
                with self._lock:
                    self._use(launch, -1)
                    self._left()
        except Exception as e:  # noqa: BLE001 - one bad client must not stop serving
            logger.warning(f"{_TAG} {self.label}: request from {peer} failed: {e}")
        finally:
            conn.close()

    def _unfit(self, keys: dict) -> dict | None:
        """Why this daemon does not serve the launch whose ranks have ``keys``
        (by GPU); None: it does."""
        if len(self.keys) < self.ranks:
            return {"starting": True}  # its ranks have not all taken their GPUs
        why = []
        if set(keys) != set(self.keys):
            shared = len(set(keys) & set(self.keys))
            why.append(
                f"it holds {len(self.keys)} GPU(s) and the launch runs on "
                f"{len(keys)}, {shared} of them the same"
            )
        for gpu in sorted(set(keys) & set(self.keys)):
            why += _diff_key(self.keys[gpu], keys[gpu])
            if len(why) > 25:
                break
        return {"why": why[:25]} if why else None

    def _closed(self) -> str | None:
        """Why no server gets the weights now; None: one does."""
        if self.stopping or self.held_by is not None:
            return "the daemon is shutting down"
        if self.stopped:
            return "the daemon's weights are stopped, until a load or a restore"
        if self._changing.locked():
            return "the daemon's weights are being stopped, loaded or restored"
        if self._unsettled() and not self._users():
            # Their launch has gone and they were not loaded again (_settle
            # failed, or a stop was under way): none takes them as loaded.
            why = f": {'; '.join(self._torn)}" if self._torn else ""
            return (
                "a launch that has gone left the experts of some layers "
                f"half-moved, and they are not loaded again{why}"
            )
        return None

    def _taken(self, launch) -> str | None:
        """(Locked.) Why ``launch`` gets none of weights one launch has at a
        time: another one has them."""
        if not any(n for x, n in self.users.items() if x != launch):
            return None
        if self.moves:
            return (
                "a launch that moves the daemon's weights (EPLB) has them, and "
                "shares them with none"
            )
        if self.across:
            return (
                "a launch across nodes has the daemon's weights, and shares "
                "them with none"
            )
        return None

    def _leaving(self, launch) -> bool:
        """(Locked.) Every other launch that has the weights is going: its
        main process attached and has gone, its ranks follow. On a daemon
        across nodes a launch's main process need not attach (another node's
        that started this daemon): one without a main process here may be."""
        here = {x["launch"] for x in self.launches.values()}
        others = [x for x, n in self.users.items() if n and x != launch]
        gone = self._mains | set(others) if self.across else self._mains
        return all(x in gone and x not in here for x in others)

    def _note_moves(self, gpu: str, said: dict) -> None:
        """A server rank says it is moving the experts of layers it maps
        (``moving``: {layer: its place}), or has (``moved``, with their
        physical -> logical ``rows``)."""
        with self._lock:
            moving = self.moving.setdefault(gpu, {})
            moving.update(said.get("moving", {}))
            for layer, place in said.get("moved", {}).items():
                moving.pop(layer, None)
                rows = self.placed.setdefault(layer, (place, {}))[1]
                rows[gpu] = tuple(said["rows"][layer])
        self._tell(gpu, ("moves", {k: v for k, v in said.items() if k != "rows"}))

    def _unsettled(self) -> dict:
        """(Locked.) The layers whose experts are not where every GPU's rank
        said: one was moving them, or the ranks left them at different
        placements. {layer: its place in the model}."""
        layers = {}
        for moving in self.moving.values():
            layers.update(moving)
        for layer, (place, rows) in self.placed.items():
            if len(rows) < len(self.holders) or len(set(rows.values())) > 1:
                layers[layer] = place
        return layers

    def _placement(self) -> dict:
        """(Locked.) Where the experts of each layer a launch left settled
        are: {layer: physical -> logical}. A layer not in it is as a load
        leaves it."""
        torn = self._unsettled()
        return {
            layer: list(next(iter(rows.values())))
            for layer, (_, rows) in self.placed.items()
            if layer not in torn
        }

    def settled(self, wrote=None) -> None:
        """A load wrote the layers at these places of the plan (None: every
        one) where it leaves them: nothing else is known of them now."""
        with self._lock:
            layers = {k: v[0] for k, v in self.placed.items()}
            for moving in self.moving.values():
                layers.update(moving)
            for layer, at in layers.items():
                if wrote is None or any(_at_or_below(p, at) for p in wrote):
                    self.placed.pop(layer, None)
                    for moving in self.moving.values():
                        moving.pop(layer, None)
            if not self._unsettled():
                self._torn = []

    def _left(self) -> None:
        """(Locked.) A launch's connection closed. Once none has the weights,
        the layers the last one was still moving experts of are written again
        from the checkpoint, before another launch gets them."""
        self._mains &= {x for x, n in self.users.items() if n}
        layers = self._unsettled()
        if not layers or self._users() or self.stopping:
            return
        if self._changing.acquire(blocking=False):  # else a load writes them
            threading.Thread(
                target=self._settle,
                args=(layers,),
                name="weight-cache-settle",
                daemon=True,
            ).start()

    def _settle(self, layers: dict) -> None:
        logger.info(
            f"{_TAG} {self.label}: the launch that was moving the experts of "
            f"{len(layers)} layer(s) has gone; loading those again"
        )
        was = self.stopped
        try:
            places = sorted(set(layers.values()))
            only = {g: self._ask(g, ("storages", places)) for g in list(self.holders)}
            why = self.load(None, only)
        except Exception as e:  # noqa: BLE001 - nobody asked: logged
            why = [repr(e)]
        with self._lock:
            self._torn = why  # the weights stay closed while it has any (_closed)
            self.stopped = self.stopped or was  # nobody asked for them to be used
        self._changing.release()
        if why:
            logger.error(f"{_TAG} {self.label}: they are not loaded again: {why}")

    def _attached(self, conn: socket.socket, peer: str) -> None:
        """A launch's main process stays connected: the launch uses the
        daemon from before its ranks take their weights, and hears `stop`,
        `load` and `restore` here once its servers serve."""
        launch = self.launches[conn]
        try:
            with self._lock:
                placement = self._placement()
            _send(conn, {"fits": True, "placement": placement})
            logger.info(f"{_TAG} {self.label}: serves the launch of {peer}")
            while True:
                try:
                    said = _recv(conn, limit=1 << 20)
                except OSError:
                    break  # it has gone
                if "serves" in said:
                    launch.update(
                        serves=True,
                        rewrite=said.get("rewrite"),
                        kv_connector=said["kv_connector"],
                    )
                else:
                    launch["replies"].put(said)
        finally:
            with self._lock:
                del self.launches[conn]
                # Its ranks' connections, beside this one: they may still run.
                ranks = self.users.get(launch["launch"], 0) > 1
            launch["replies"].put({"ranks": ranks})  # no answer of its own
        logger.info(f"{_TAG} {self.label}: the launch of {peer} has gone")

    def _change(self, conn: socket.socket, req: dict) -> None:
        """`stop`, `load` or `restore`: answers why it was not done ([]: it
        was), whether the servers are stopped or one could not go on, and
        ``failed``: not done after it began, so the weights or the servers are
        not as it found them; ``busy``: another one is under way."""
        if not self._changing.acquire(blocking=False):
            why = "another stop, load or restore is under way"
            _send(conn, {"why": [why], "busy": True})
            return
        # What a restore did; `writing` once a load writes, `unfit` where a
        # restore left the weights not fit to use.
        said: dict = {}
        before = self.stopped, self.unfollowed
        try:
            try:
                if req["cmd"] == "restore":
                    why = self.restore(said)
                elif req["cmd"] == "stop":
                    why = self.stop()
                else:
                    if "stops_itself" in req:  # the launch that does
                        self._stops_itself = (req["stops_itself"], conn)
                    why = self.load(req["model"], None, said)
            except Exception as e:  # noqa: BLE001 - told to whoever asked
                why = [f"{req['cmd']} failed: {e!r}"]
            now = self.stopped, self.unfollowed
            began = said.pop("writing", False) | said.pop("unfit", False)
            state = {
                "stopped": now[0],
                "unfollowed": now[1],
                "failed": bool(why) and (began or now != before),
            }
        finally:
            self._stops_itself = None
            self._changing.release()
        # Answered once another may begin: whoever asked may ask again at once.
        _send(conn, {"why": why, **state, **said})

    def stopped_by_launch(self) -> list[str]:
        """Before a load writes: for one whose launch stops its servers
        itself (`_stops_itself`), say ready and wait until the launch says
        they are stopped. Returns why the load does not go on ([]: it does,
        or is no such load)."""
        if self._stops_itself is None:
            return []
        conn = self._stops_itself[1]
        try:
            _send(conn, {"ready": True})
            conn.settimeout(_NOTICE_TIMEOUT_S)
            go = _recv(conn, limit=1 << 20).get("go")
            conn.settimeout(None)
        except Exception:  # noqa: BLE001 - gone, or nothing said in time
            go = False
        return [] if go else ["its launch did not say that its servers are stopped"]

    def undo(self) -> tuple[list[str], list[str]]:
        """Have the servers hold their engines, ending no request, and undo
        what their components did to the weights since the load (EPLB moves
        its experts back): (what was undone, why one could not). They stay
        held until `resume`."""
        said: list = []
        why = self._tell_launches({"event": "undo"}, said)
        return [u for s in said for u in s.get("undone") or ()], why

    def _tell_launches(
        self,
        event: dict,
        answers: list | None = None,
        kv_connector: bool | None = None,
    ) -> list[str]:
        """Give ``event`` to every launch that has the weights and wait for
        each one's answer (kept in ``answers``). Returns why one could not do
        as told. A launch whose main process goes while it is told, its ranks
        not yet, refuses a `stop` only: a load that is done must not fail for
        it at the `use`, and what a restore writes after an `undo` is told by
        a stop. ``kv_connector``: only to those with one, or to those without.
        Not to a launch that stops its servers itself (`_stops_itself`)."""
        itself = self._stops_itself and self._stops_itself[0]
        with self._lock:
            launches = [
                (c, x)
                for c, x in self.launches.items()
                if x["serves"]
                and kv_connector in (None, x["kv_connector"])
                and x["launch"] != itself
            ]
        why = []
        for conn, launch in launches:
            while not launch["replies"].empty():  # to a notice given up on
                launch["replies"].get_nowait()
            with contextlib.suppress(OSError):
                _send(conn, event)
        for _, launch in launches:
            try:
                said = launch["replies"].get(timeout=_NOTICE_TIMEOUT_S)
            except queue.Empty:
                said = {"why": f"no answer in {_NOTICE_TIMEOUT_S}s"}
            if said.get("ranks") and event["event"] == "stop":
                # Gone while it was told, its ranks not yet: as `cannot_stop`.
                said = {
                    "why": "its main process has let go of this daemon, and "
                    "its ranks have not: it cannot be told"
                }
            if event["event"] == "use":  # else it stays stopped until told again
                launch["unfollowed"] = bool(said.get("why"))
            if answers is not None:
                answers.append(said)
            if said.get("why"):
                why.append(f"the server of {launch['peer']}: {said['why']}")
        return why

    @property
    def unfollowed(self) -> bool:
        """A server that has the weights could not go on at the last resume."""
        return any(x["unfollowed"] for x in list(self.launches.values()))

    def cannot_stop(self, rewrite: bool = False) -> list[str]:
        """Why the servers that have the weights could not stop using them
        ([]: they could); ``rewrite``: nor go on once they hold other values.
        A launch that stops its servers itself (`_stops_itself`) need not
        hear this daemon."""
        with self._lock:
            launches = list(self.launches.values())
            heard = {x["launch"] for x in launches if x["serves"]}
            if self._stops_itself:
                heard.add(self._stops_itself[0])
            deaf = [x for x, n in self.users.items() if n and x not in heard]
        why = [
            f"the server of {x['peer']}: {x['rewrite']}"
            for x in launches
            if rewrite and x["rewrite"]
        ]
        if deaf:
            why.append(
                f"{len(deaf)} launch(es) that have them cannot be told: their "
                "servers are still starting, or their main process has let go "
                "of this daemon"
            )
        return why

    def stop(
        self, load: str | None = None, firm: bool = False, restore: bool = False
    ) -> list[str]:
        """`stop`: the weights are not to be used (``load``: for the load of
        that checkpoint; ``restore``: the one held, written again by a
        `restore`). The servers end the requests they have; those with a KV
        connector end none and refuse with any in flight, so they are told
        first: no other server has ended one for a stop they refuse. Returns
        once no server runs anything on the weights, and none does until
        `resume`. Returns why not ([]: done), and then the servers use them
        as before; ``firm``: they stay stopped whatever a server answers, and
        the weights are held as while a load writes them (not fit to use: a
        load of the checkpoint held writes it whole)."""
        why = [] if firm else self.cannot_stop()
        if why:
            return why
        with self._lock:
            was, self.stopped = self.stopped, True
            unfit = list(self.holders) if firm else ()
        for gpu in unfit:
            with contextlib.suppress(OSError):  # a rank that has gone
                self._tell(gpu, "writing")
        event = {"event": "stop", "load": load, "restore": restore}
        why = self._tell_launches(event, kv_connector=True)
        if firm or not why:
            why += self._tell_launches(event, kv_connector=False)
        if why and not firm and not was:  # a stop before this one stays
            self.resume(changed=False)
        return why

    def resume(
        self, changed: bool, keys: dict | None = None, model: str | None = None
    ) -> list[str]:
        """The weights are to be used (again); ``changed``: they hold other
        values than at the stop (``model``'s), under ``keys`` (by GPU).
        Returns why a server that has them could not go on."""
        with self._lock:
            self.keys.update(keys or {})
            self.stopped = False
        return self._tell_launches({"event": "use", "changed": changed, "model": model})

    def _hold(self, conn: socket.socket, by) -> None:
        """For whoever is about to stop this daemon (``by``: the ranks of one
        launch ask each for their GPU): if no server has its weights now, none
        gets them while such a connection stays open. Found and refused under
        one lock, so no server slips in between."""
        with self._lock:
            free = self.held_by in (None, by)
            # Its own launch's connections do not keep it: that launch asks.
            # The others' are counted by launch: a server has several.
            others = [x for x, n in self.users.items() if n and x != by]
            clients = len(others)
            held = free and not (clients or self.stopping)
            if held:
                self.held_by = by
                self.holds += 1
        if not held:
            _send(conn, {"held": False, "clients": clients})
            return
        try:
            _send(conn, {"held": True, "clients": clients})  # the holder may be gone
            with contextlib.suppress(OSError):
                while conn.recv(1 << 12):
                    pass
        finally:  # gone without stopping the daemon: servers may come again
            with self._lock:
                self.holds -= 1
                if not self.holds:
                    self.held_by = None
                    self.idle_since = time.monotonic()

    def _serve(self, conn: socket.socket, gpu: str, peer: str) -> None:
        handed_out, data = self._ask(gpu, "get")
        if not handed_out:
            _send_bytes(conn, data)
            return
        with self._lock:
            self.clients[gpu] += 1
        try:
            _send_bytes(conn, data)
            logger.info(f"{_TAG} {self.label}: served {gpu} to {peer}")
            # The connection stays open while the client lives, so each side
            # sees the other go away; on it the client says where it moves
            # experts. Read to its end: what it sent before it died counts.
            while True:
                try:
                    said = _recv(conn, limit=1 << 24)
                except OSError:
                    break
                self._note_moves(gpu, said)
        finally:
            with self._lock:
                self.clients[gpu] -= 1
            self._tell(gpu, "gone")
        logger.info(f"{_TAG} {self.label}: {peer} disconnected from {gpu}")
