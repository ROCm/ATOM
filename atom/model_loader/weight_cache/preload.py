# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_PRELOAD: what a launch and its daemon share: the launch's record,
what a daemon cannot serve (`unsupported`), what a parallel first start does
not take (`parallel_unsupported`, `mono_refusal`), starting a daemon with a
server's own launch, stopping one and waiting for its memory."""

from __future__ import annotations

import atexit
import base64
import contextlib
import copy
import glob
import hashlib
import json
import os
import pickle
import signal
import subprocess
import sys
import time

import psutil

from atom.model_loader.weight_cache.key import _ENV_VARS
from atom.model_loader.weight_cache.transport import (
    PROTOCOL,
    _connect,
    _recv,
    _send,
    daemon_alive,
    daemon_files,
    daemon_state,
    identity_bdf,
    socket_dir,
)
from atom.model_loader.weight_cache.values import _TAG, _Miss, logger
from atom.utils import envs
from atom.utils.pci_topology import PCI_SYSFS_ROOT

# Starts the daemon in a new session and exits at once, so the daemon is no
# server's descendant: a server's shutdown kills its whole process tree, and a
# terminal's Ctrl-C signals its whole process group.
# It runs on the CPUs the launch was recorded with.
_DETACH = (
    "import os, subprocess, sys\n"
    "os.sched_setaffinity(0, [int(c) for c in sys.argv[2].split(',')])\n"
    "with open(sys.argv[1], 'ab') as log:\n"
    "    p = subprocess.Popen(sys.argv[3:], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)\n"
    "print(p.pid)\n"
)


def _initial_environ() -> dict[str, str]:
    """This process's environment as it was at exec, before imports changed it."""
    try:
        with open("/proc/self/environ", "rb") as f:
            raw = f.read()
    except OSError:
        return dict(os.environ)
    env = {}
    for item in raw.split(b"\0"):
        k, sep, v = item.partition(b"=")
        if sep and k:
            env[os.fsdecode(k)] = os.fsdecode(v)
    return env


def _pid_running(pid, created=None) -> bool:
    """Alive and not a zombie (the container's PID 1 may never reap);
    ``created``: and the process started then, not a later one with its pid."""
    if not pid:
        return False
    try:
        proc = psutil.Process(int(pid))
        # Within a tick or two: the boot time psutil adds can shift a second.
        if created is not None and abs(proc.create_time() - created) > 2:
            return False
        status = proc.status()
    except (psutil.Error, ValueError, TypeError):
        return False
    return status not in (psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD)


def _ancestors(pid: int) -> list[int]:
    try:
        return [p.pid for p in psutil.Process(pid).parents()]
    except psutil.Error:
        return []


def _remove(*paths: str) -> None:
    for p in paths:
        with contextlib.suppress(OSError):
            os.unlink(p)


def _prune_logs(d: str, keep: int = 9) -> None:
    """Keep the newest daemon logs only (one more is about to start)."""
    logs = []
    for p in glob.glob(os.path.join(d, "daemon_*.log")):
        with contextlib.suppress(OSError):
            logs.append((os.path.getmtime(p), p))
    _remove(*[p for _, p in sorted(logs)[:-keep]])


def prune_daemon_files() -> None:
    """Remove the sockets daemons that are gone left here (one that was
    killed leaves its own)."""
    _remove(*[path for pid, path in daemon_files() if not _pid_running(pid)])


def _launch_path(launch: str) -> str:
    """Where the main process of ``launch`` records it (record_launch)."""
    return os.path.join(socket_dir(), f"launch_{launch}.json")


# Asked of a process of its own: a GPU runtime in a launch's main process
# would hold device memory on its first GPU for good.
_PROBE = (
    "import json, torch\n"
    "from atom.model_loader.weight_cache.transport import gpu_identity\n"
    "n = torch.cuda.device_count()\n"
    "print(json.dumps([gpu_identity(torch.device('cuda', i)) for i in range(n)]))\n"
)


def gpu_identities() -> list[str]:
    """gpu_identity of the GPUs this process's children see, by index."""
    out = subprocess.run(
        [sys.executable, "-c", _PROBE],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if out.returncode != 0:
        raise RuntimeError(f"no GPU could be asked: {out.stderr.strip()[-500:]}")
    return json.loads(out.stdout.strip().splitlines()[-1])


def vram_used(identity: str) -> int | None:
    """Device memory in use on a GPU, as the kernel counts it (no GPU
    runtime needed); None: it does not say."""
    try:
        used = PCI_SYSFS_ROOT / identity_bdf(identity) / "mem_info_vram_used"
        return int(used.read_text())
    except (OSError, ValueError):
        return None


def await_freed(used, used0: int | None, size: int, where) -> None:
    """Wait until a stopped daemon's memory on a GPU is free: the driver
    releases an exited process's device memory asynchronously, so a load
    that starts at once can still find the GPU full. ``used()``: what is in
    use there (None: it does not say), ``used0`` before the stop; ``size``:
    what the daemon held (0: unknown, it was loading)."""
    if used0 is None:
        return
    deadline = time.monotonic() + 120
    last, steady_since, fell = used0, time.monotonic(), False
    while time.monotonic() < deadline:
        now = used()
        if now is None or (size and now <= used0 - 0.9 * size):
            return
        if now != last:
            fell = fell or now < used0
            last, steady_since = now, time.monotonic()
        elif not size and time.monotonic() - steady_since > (2 if fell else 10):
            return  # freed and settled, or nothing came free
        time.sleep(0.2)
    logger.warning(
        f"{_TAG} the stopped daemon's memory is still not free on {where} after 120s"
    )


def session_holds(session: dict, path: str) -> bool:
    """Whether the daemon of a launch's session (session.open_session) holds
    this GPU still: not gone (its ranks stop one they cannot use), and not
    another one in its place."""
    held = (daemon_state(path) or {}).get("socket") if daemon_alive(path) else None
    return held == session["socket"]


def unsupported(config) -> list[str]:
    """What in a launch the cache does not serve. Servers map the daemon's
    weights: a runner of another class may write them in place (RLHF
    updates) or share them its own way (RapidServe); EPLB moves experts in
    them, and has its daemon to itself (`_Server.moves`). A daemon serves
    the GPUs of its own node. A daemon has no device
    communicators (sequence parallelism builds on them), a server builds
    its model without its weights (--fake-eplb makes a tensor from one), and
    streaming online quantization swaps parameters the daemon's diff holds.
    DWDP exports its expert slices to its peers over CUDA IPC, and torch
    exports only its own allocator's blocks, not memory mapped from a daemon.
    Asked by a launch's main process, and by a daemon of the launch it is
    started as."""
    default_runner = "atom.model_engine.model_runner.ModelRunner"
    streams = envs.ATOM_ONLINE_QUANT_STREAMING and config.online_quant_config
    pc = config.parallel_config
    checks = (
        (config.runner_qualname, config.runner_qualname != default_runner),
        ("--fake-eplb", config.fake_eplb),
        ("streaming online quantization", bool(streams)),
        ("pipeline parallelism", config.pipeline_parallel_size > 1),
        ("sequence parallelism", config.sequence_parallel_size > 1),
        # Not is_multinode_dp, which is also true of a worker's own rank > 0.
        (
            "data parallelism across nodes",
            pc.data_parallel_size_local < pc.data_parallel_size,
        ),
        ("tensor parallelism across nodes", config.is_multinode_tp),
        ("--enable-dwdp", config.enable_dwdp),
    )
    return [name for name, used in checks if used]


def mono_refusal() -> str | None:
    """Why no checkpoint is written under the weights of a launch with mono
    kernels on (None: they are off): what its runners answer to a `load`
    (ModelRunner.other_weights_refusal), and a parallel first start at
    startup."""
    if not envs.ATOM_MONO_ENABLE:
        return None
    return (
        "mono kernels may serve, and keep copies of the weights "
        "(ATOM_MONO_ENABLE=0 serves without them)"
    )


def parallel_unsupported(config) -> list[str]:
    """Why a parallel first start does not take a launch, as far as its main
    process can tell before anything starts: what would move the placeholders
    or keep copies of them, what refuses the write of the checkpoint
    (daemon._HeldLoad), and what its engines would refuse once it is written
    (EngineCore.weights_stop_refusal). What only they can tell, they say then
    (session.serve_notices)."""
    eplb = "EPLB (--eplb-enable) would move experts under the checkpoint being written"
    mono = mono_refusal()
    draft = (
        "its drafter is a checkpoint of its own, which a parallel first start "
        "does not write"
    )
    kv = "its KV connector (P/D, an offload tier) takes no load of its weights"
    spec = config.speculative_config
    checks = (
        (eplb, config.eplb_enable),
        (mono, mono is not None),
        ("--load_dummy loads no checkpoint", bool(config.load_dummy)),
        (draft, bool(spec and spec.standalone_checkpoint())),
        (kv, bool(config.kv_transfer_config)),
    )
    return [why for why, used in checks if used]


class _InUse(RuntimeError):
    """The daemon on a launch's GPUs can neither be used nor be stopped."""


def _detail(reasons: list[str]) -> str:
    return "\n  ".join(reasons[:25]) or "another rank cannot (see its log)"


def _fail(label: str, reasons: list[str], pid=None) -> _InUse:
    return _InUse(
        f"{_TAG} {label}: ATOM_PRELOAD cannot use or replace the weight cache daemon"
        f"{f' (pid {pid})' if pid else ''}: {_detail(reasons)}\nFix the cause above, or launch "
        "without ATOM_PRELOAD once the daemon is gone (python -m "
        "atom.model_loader.weight_cache shutdown; --force stops one that servers use)."
    )


def _off(why: str) -> None:
    logger.warning(
        f"{_TAG} ATOM_PRELOAD is off for this launch, which loads from disk: {why}"
    )


class _Engine:
    """A launch's engine arguments, as `run_daemon` takes an API server's, and
    whether it asked for a parallel first start."""

    def __init__(self, model: str, kwargs: dict, placeholders: bool):
        self.model, self.kwargs, self.placeholders = model, kwargs, placeholders

    def _get_engine_kwargs(self) -> dict:
        """A copy: a Config keeps and fills what it is given."""
        return copy.deepcopy(self.kwargs)


def launch_engine(path: str) -> _Engine:
    """The engine arguments of the launch recorded at ``path``."""
    with open(path) as f:
        return _Engine(*pickle.loads(base64.b64decode(json.load(f)["engine"])))


def record_launch(model: str, kwargs: dict, placeholders: bool) -> str | None:
    """Called by a launch's main process (ATOM_PRELOAD) before it starts
    any process: save its engine's arguments (LLMEngine's) and its
    environment, to start a daemon with. Returns the launch's name, which its
    session carries to its processes (session.open_session); None: the
    launch goes without the cache. ``placeholders``: saved with them, for
    that daemon (a parallel first start)."""
    if os.getpid() == 1:
        # Its exit stops the container, and the daemon in it.
        _off(
            "this server is its container's PID 1, so no daemon would outlive "
            "it. Give the container a long-lived command and start the server "
            "inside it"
        )
        return None
    launch = f"{os.getpid()}_{time.time()!r}"
    try:
        _record_launch(launch, model, kwargs, placeholders)
    except Exception as e:  # noqa: BLE001 - the launch runs all the same
        _off(f"its launch cannot be recorded ({e!r})")
        return None
    return launch


def _record_launch(launch: str, model: str, kwargs: dict, placeholders: bool) -> None:
    d = socket_dir()
    # The records of launches that are gone, with any file beside one.
    for old in glob.glob(os.path.join(d, "launch_*.json*")):
        with contextlib.suppress(ValueError, IndexError):
            if not _pid_running(int(os.path.basename(old).split("_")[1])):
                _remove(old)
    path = _launch_path(launch)
    # As it was at exec, with the settings loading goes by and the GPUs
    # (gpu_identities) as they are now, set or not: a launch that is a script
    # may have changed them itself.
    env = _initial_environ()
    gpus = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
    for k in (*_ENV_VARS, *gpus):
        env.pop(k, None)
        if k in os.environ:
            env[k] = os.environ[k]
    engine = pickle.dumps((model, kwargs, placeholders))
    record = {
        # The daemon reads the engine's arguments back from this file.
        "argv": [sys.executable, "-m", __package__, "daemon", path],
        "engine": base64.b64encode(engine).decode(),
        "cwd": os.getcwd(),
        "env": env,
        "cpus": sorted(os.sched_getaffinity(0)),
    }
    # 0600: it holds the environment.
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(record, f)
    atexit.register(_remove, path)


def _spawn_daemon(launch: str) -> dict:
    """Start a daemon with the engine arguments and environment ``launch``
    recorded (its main process does, once): the daemon's main pid, when it
    started, and its log. Raises _Miss."""
    try:
        with open(_launch_path(launch)) as f:
            record = json.load(f)
        _prune_logs(socket_dir())
        log = os.path.join(
            socket_dir(), f"daemon_{time.strftime('%Y%m%d-%H%M%S')}_{os.getpid()}.log"
        )
        cpus = ",".join(map(str, record["cpus"]))
        out = subprocess.run(
            [sys.executable, "-c", _DETACH, log, cpus, *record["argv"]],
            cwd=record["cwd"],
            env=record["env"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            start_new_session=True,
            timeout=120,
            check=False,
        )
        if out.returncode != 0:
            raise RuntimeError(
                f"launcher exited with {out.returncode}: {out.stderr.strip()[-2000:]}"
            )
        pid = int(out.stdout.split()[-1])  # last: a startup hook may print too
    except Exception as e:  # noqa: BLE001
        raise _Miss(f"could not start a weight cache daemon: {e!r}") from None
    # With when it started: its pid alone may come to name another process.
    created = None  # gone already: nobody finds it running
    with contextlib.suppress(psutil.Error):
        created = psutil.Process(pid).create_time()
    return {"pid": pid, "log": log, "created": created}


_STOP_S = 180


def _stop_pid(main: int, running, timeout_s: float) -> bool:
    """SIGTERM to a daemon's main process, then wait while ``running()``:
    False when it still does ``timeout_s`` later."""
    with contextlib.suppress(ProcessLookupError):
        os.kill(main, signal.SIGTERM)
    deadline = time.monotonic() + timeout_s
    while running():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.5)
    return True


def stop_started(started: dict) -> None:
    """Stop the daemon `_spawn_daemon` started, by its main pid (it may hold
    no GPU to be found by yet), and wait until it has gone, which it has once
    its ranks have. Raises, as `stop_daemon`, when it has not."""
    pid, created = started["pid"], started["created"]
    # Gone as it was started, or since: its pid may name another process.
    if created is None or not _pid_running(pid, created):
        return
    if not _stop_pid(pid, lambda: _pid_running(pid, created), _STOP_S):
        raise RuntimeError(
            f"the weight cache daemon (pid {pid}) has not exited {_STOP_S}s after "
            "SIGTERM"
        )


def stop_daemon(path: str, timeout_s: float = _STOP_S) -> int | None:
    """Stop the daemon holding this GPU (SIGTERM to its main process) and wait
    until its process on this GPU has exited, so its device memory is free.
    Returns the main pid; None when no daemon holds the GPU."""
    deadline = time.monotonic() + 5
    while True:
        if not daemon_alive(path):
            return None
        state = daemon_state(path) or {}
        if _pid_running(state.get("pid")) or time.monotonic() > deadline:
            break
        # The lock is taken just before the state is written (over that of a
        # daemon that died here).
        time.sleep(0.2)
    proc, main = state.get("pid"), state.get("daemon_pid")
    why = None
    if not _pid_running(proc):
        why = (
            f"the daemon holding {path}.lock (pid {proc}) does not run in this PID "
            "namespace (another container?); stop it where it runs"
        )
    elif not main or main not in _ancestors(proc):
        why = f"cannot find the main process of the daemon holding {path}.lock (process {proc})"
    if why:
        if not daemon_alive(path):
            return None  # it exited by itself meanwhile
        raise RuntimeError(why)
    if main == 1:
        raise RuntimeError(
            "the daemon's main process is this container's PID 1: stopping it would "
            "stop the container. Stop the container, or run the daemon under an init "
            "process"
        )
    # The GPU's process lets go of the lock early in its shutdown; its device
    # memory is free only once the process has exited.
    if not _stop_pid(main, lambda: daemon_alive(path) or _pid_running(proc), timeout_s):
        raise RuntimeError(
            f"the weight cache daemon (pid {main}) has not exited on this GPU "
            f"{timeout_s:.0f}s after SIGTERM (process {proc})"
        )
    return main


def _uncacheable_file(key: dict) -> str:
    digest = hashlib.sha256(json.dumps(key, sort_keys=True, default=str).encode())
    return os.path.join(socket_dir(), f"uncacheable_{digest.hexdigest()[:16]}")


def mark_uncacheable(key: dict, why: list[str]) -> None:
    """A daemon's load with this key left state the cache cannot share, and
    would again: launches with it load from disk, until `shutdown` (after a
    change to loading code, as for everything the key does not see)."""
    with contextlib.suppress(OSError), open(_uncacheable_file(key), "w") as f:
        json.dump(why[:10], f)


def uncacheable(key: dict) -> list[str] | None:
    """Why (mark_uncacheable); None: not marked."""
    try:
        with open(_uncacheable_file(key)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def uncacheable_marks() -> list[str]:
    """The marks here (mark_uncacheable), whatever load each is of."""
    return glob.glob(os.path.join(socket_dir(), "uncacheable_*"))


def forget_uncacheable() -> int:
    marks = uncacheable_marks()
    _remove(*marks)
    return len(marks)


def _hold_unused(path: str, launch: str | None = None, wait_s: float = 5):
    """Before stopping the daemon that holds this GPU. (connection, None):
    no server uses that daemon, and none gets its weights while the
    connection is open; the ranks of one ``launch`` each get one. (None,
    None): no daemon holds this GPU. (None, why): it must not be stopped."""
    # Whoever asks for the same launch stops the same daemon together.
    by = launch or f"pid {os.getpid()}"
    deadline = time.monotonic() + wait_s
    while True:  # this server has just closed its own connection
        others, sock = None, None
        try:
            sock = _connect(path, timeout=10)
            _send(sock, {"cmd": "hold", "v": PROTOCOL, "by": by})
            reply = _recv(sock)
            if reply.get("held"):
                sock.settimeout(None)
                return sock, None
            if "error" in reply:
                sock.close()
                return None, reply["error"]
            others = reply.get("clients") or None  # none: it is being stopped
        except (FileNotFoundError, ConnectionRefusedError):
            # Its socket is not there (any more): gone, or of another version.
            if not daemon_alive(path):
                return None, None
        except Exception as e:  # noqa: BLE001 - every rank must reach the agreement
            if sock is not None:
                sock.close()
            if not daemon_alive(path):
                return None, None  # it exited by itself while it was asked
            return None, f"could not ask the daemon whether servers use it: {e!r}"
        if sock is not None:
            sock.close()
        if time.monotonic() > deadline:
            break
        time.sleep(0.1)
    if others is None:
        return None, (
            "the daemon on this GPU is being stopped, or does not answer (one "
            "started by another version of ATOM does not: stop it with python -m "
            "atom.model_loader.weight_cache shutdown --force)"
        )
    return None, (
        f"{others} other running server(s) use the daemon's weights; they keep them "
        "in memory, so a new daemon would not fit. Stop them first"
    )
