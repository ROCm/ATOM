# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A server launch's side of the weight cache, in its main process: find the
daemon that serves the launch, or start or replace one. Once, and before any
rank process runs: the ranks map what this found (their Config carries it),
or, where they cannot use it after all, stop it (client)."""

from __future__ import annotations

import contextlib
import copy
import os
import socket
import threading
import time
from typing import NamedTuple

from atom.config import local_device_index
from atom.model_engine.engine_core_mgr import launch_ranks
from atom.model_engine.engine_utility import WEIGHTS_IN_USE_CMD, WEIGHTS_STOPPED_CMD
from atom.model_engine.request import SERVER_ABORT_REASON
from atom.model_loader.weight_cache.key import compute_key
from atom.model_loader.weight_cache.preload import (
    _detail,
    _fail,
    _hold_unused,
    _InUse,
    _off,
    _spawn_daemon,
    await_freed,
    gpu_identities,
    parallel_unsupported,
    record_launch,
    session_holds,
    stop_daemon,
    stop_started,
    uncacheable,
    uncacheable_marks,
    unsupported,
    vram_used,
)
from atom.model_loader.weight_cache.transport import (
    PROTOCOL,
    _answered,
    _recv,
    _send,
    daemon_alive,
    daemon_socket,
    daemon_state,
    gpu_path,
    running_daemons,
)
from atom.model_loader.weight_cache.values import _TAG, _Miss, logger

# The launch's connection to its daemon's socket: open, the launch uses the
# daemon, from before its ranks take their weights.
_control: socket.socket | None = None
# What this process's launch decided (_find_or_start), while it uses a
# daemon: its ranks have it in their Config (weight_cache_session).
_session: dict | None = None
# The launch's servers are stopped by its daemon, and not resumed (_listen).
_stopped = False
# Why they serve nothing more: the daemon went while they were stopped.
_lost: str | None = None
# The launch's ranks (_Rank), kept for serve_notices.
_mine: list = []
# Where the daemon says the launch before left the experts it moved
# (_Server._placement), for the launch's ranks.
_placement: dict = {}


class _Rank(NamedTuple):
    """One rank process of the launch, before it runs."""

    path: str  # its GPU's name (gpu_path)
    gpu: str  # gpu_identity
    key: dict  # its cache key, as a daemon's main process has its ranks'


def _ranks(config) -> list[_Rank]:
    gpus = gpu_identities()
    ranks = []
    # A copy: laying the ranks out is the engine's to do to the Config.
    for rank, cfg in launch_ranks(copy.deepcopy(config)):
        gpu = gpus[local_device_index(cfg, rank)]
        key = compute_key(cfg, rank)
        ranks.append(_Rank(gpu_path(gpu), gpu, key))
    return ranks


def open_session(config, model: str, kwargs: dict, placeholders: bool) -> bool:
    """Called once by an engine's main process (ATOM_PRELOAD) with its
    Config and the engine arguments it comes from (LLMEngine's), before it
    starts its ranks. True: its launch uses a daemon, which its ranks find in
    their Config (``weight_cache_session``), and the session is this engine's
    to serve (`serve_notices`) and to close (`close_session`). False: it goes
    without the cache, and calls neither. Raises when the daemon on the
    launch's GPUs can neither be used nor be stopped (preload._InUse).
    ``placeholders``: a daemon it starts hands its weights out before it has
    loaded them (a parallel first start), told so in its launch's record;
    refused here for what such a start does not take (`parallel_unsupported`)."""
    global _session
    if _session is not None:
        # One launch a process: this engine's ranks must not take, or stop,
        # the daemon of the one that has it, whose session stays as it is.
        _off("another engine of this process already uses a weight cache daemon")
        return False
    why = unsupported(config)
    if why:
        _off(f"the weight cache does not support {', '.join(why)}")
        return False
    refused = parallel_unsupported(config) if placeholders else []
    if refused:
        raise RuntimeError(
            f"{_TAG} ATOM_PRELOAD=parallel does not take this launch: "
            f"{'; '.join(refused)}. Start it with ATOM_PRELOAD=1"
        )
    launch = record_launch(model, kwargs, placeholders)
    if launch is None:
        return False
    try:
        session = _launch_session(config, launch)
    except _Miss as e:
        _off(str(e))
        return False
    except _InUse:
        raise
    except Exception as e:  # noqa: BLE001 - the launch runs all the same
        _off(f"its weight cache daemon could not be set up ({e!r})")
        return False
    if placeholders and session.get("started"):
        session["placeholders"] = True  # its ranks take them (serve_notices)
    config.weight_cache_session = _session = session
    return True


def close_session() -> None:
    """The launch uses its daemon no more: the engine whose session it is
    closes, or its ranks load from disk."""
    global _control, _session, _stopped, _lost
    _session, _stopped, _lost = None, False, None
    conn, _control = _control, None
    if conn is not None:
        with contextlib.suppress(OSError):
            conn.shutdown(socket.SHUT_RDWR)  # wakes the thread that listens
        conn.close()


def _launch_session(config, launch: str) -> dict:
    """`_find_or_start` for the launch's ranks. With no daemon here and no
    load found uncacheable there is nothing to find: its daemon is started
    first, ahead of the seconds the launch's GPUs and keys take to tell."""
    started = None
    if not (running_daemons() or uncacheable_marks()):
        started = _spawn_daemon(launch)
    try:
        return _find_or_start(_ranks(config), launch, started)
    except BaseException as e:  # an interrupt too: the daemon would stay
        if started is not None:
            logger.warning(
                f"{_TAG} the launch stops the weight cache daemon it started (pid "
                f"{started['pid']}, log {started['log']}): {e!r}"
            )
            try:
                stop_started(started)  # the launch's disk load needs its GPUs
            except RuntimeError as stuck:
                # It may hold no GPU yet: `shutdown` would not find it.
                why = (
                    f"{_TAG} the launch could not stop the weight cache daemon it "
                    f"started (pid {started['pid']}): {stuck}. End that process by "
                    f"hand; its log: {started['log']}"
                )
                if isinstance(e, Exception):
                    raise _InUse(why) from e
                logger.error(why)  # an interrupt stays the interrupt
        raise


def _find_or_start(ranks: list[_Rank], launch: str, started: dict | None) -> dict:
    """The session of ``launch``: the daemon its ranks take their weights from
    (client.load_from_cache), the one ``started`` ahead if any. One on its GPUs
    that does not serve it is stopped first. Raises _Miss: it loads from disk."""
    paths = [r.path for r in ranks]
    _mine[:] = ranks
    session = {"launch": launch, "paths": paths}
    # Not where its own was started: that one holds them once its ranks run.
    held = {p: daemon_state(p) or {} for p in paths if not started and daemon_alive(p)}
    if held:
        daemons = {(s.get("daemon_pid"), s.get("socket")) for s in held.values()}
        pid, sock = next(iter(daemons))
        if len(daemons) > 1:
            pid, reasons = None, ["daemons of several launches hold its GPUs"]
        elif len(held) < len(paths):
            reasons = ["it holds only some of this launch's GPUs"]
        elif sock is None:
            reasons = ["another version of ATOM started it"]
        else:
            reasons = _attach(sock, ranks, launch, False)
            if not reasons:
                log = next(iter(held.values())).get("log")
                return {
                    **session,
                    "socket": sock,
                    "pid": pid,
                    "log": log,
                    "placement": dict(_placement),
                }
        logger.warning(
            f"{_TAG} the weight cache daemon{f' (pid {pid})' if pid else ''} cannot "
            f"be used here, and is stopped unless servers use it:\n  {_detail(reasons)}"
        )
        _stop_daemon([r for r in ranks if r.path in held], held, reasons, pid, launch)
    marked = next((m for m in map(uncacheable, (r.key for r in ranks)) if m), None)
    if marked is not None:
        raise _Miss(
            "a daemon found that this load leaves state the cache cannot share "
            "(python -m atom.model_loader.weight_cache shutdown forgets this):\n  "
            + _detail(marked)
        )
    started = started or _spawn_daemon(launch)
    logger.info(
        f"{_TAG} started weight cache daemon pid {started['pid']} (log "
        f"{started['log']}); the ranks wait for its weights"
    )
    return {
        **session,
        **started,
        "socket": daemon_socket(started["pid"]),
        "started": True,
    }


def serve_notices(tell) -> bool:
    """Called by the engine whose session this is (`open_session` True) once
    its ranks serve, with its engines' utility command (``tell(cmd,
    **args)``: every engine's answer, raising why one could not): from here
    on they do what the daemon's `stop`, `load` and `restore` ask of the
    servers that have its weights. False: the session is closed, no longer
    that engine's to close (the process's next engine may open one). Raises
    for a parallel first start that must not serve: its daemon does not say
    that it wrote its checkpoint, or its engines could not go on with it."""
    # A parallel first start: its ranks took placeholders of the daemon it
    # started, which writes them; its attach below waits for that.
    placeholders = bool(_session.get("placeholders"))
    if not all(session_holds(_session, p) for p in _session["paths"]):
        if placeholders:
            raise _unwritten("holds its GPUs no more")
        # No daemon to ask from here: its ranks could not use its weights and
        # stopped it (client), or it has gone since they took them.
        logger.warning(
            f"{_TAG} this launch's weight cache daemon (pid {_session['pid']}) "
            "holds its GPUs no more: its ranks stopped it and loaded from disk "
            "(their logs say why), or it has gone since they took its weights, "
            "which they keep. Its weights cannot be stopped, loaded or restored "
            "from here"
        )
        close_session()
        return False
    # The launch started the daemon: its ranks have its weights by now.
    why = (
        []
        if _control is not None
        else _attach(_session["socket"], _mine, _session["launch"], placeholders)
    )
    if why:
        if placeholders:
            raise _unwritten(f"does not take its main process ({'; '.join(why)})")
        # Its ranks keep the weights they mapped; nothing here can change them.
        logger.warning(
            f"{_TAG} this launch's weight cache daemon does not take its main "
            "process, so its weights cannot be stopped, loaded or restored from "
            f"here:\n  {_detail(why)}"
        )
        close_session()
        return False
    try:
        _stop(tell, True)  # only asked whether it could: no request ends
        why = None
    except Exception as e:  # told to whoever asks for a load
        why = str(e) or repr(e)
        if placeholders:
            # They keep what they made of the placeholders they started on.
            raise RuntimeError(
                f"{_TAG} this launch asked for a parallel first start, and its "
                "engines cannot go on with the checkpoint written under them: "
                f"{why}. Start it again: its daemon holds the checkpoint now"
            ) from e
        logger.info(f"{_TAG} this server will refuse a load of other weights: {why}")
    # Placeholders its engines started on are followed as a load is.
    tell(WEIGHTS_IN_USE_CMD, changed=placeholders)
    with contextlib.suppress(OSError):  # the daemon may have gone
        _send(_control, {"serves": True, "rewrite": why})
    threading.Thread(
        target=_listen, args=(_control, tell), name="weight-cache", daemon=True
    ).start()
    return True


def _unwritten(why: str) -> RuntimeError:
    """A parallel first start that must not serve: the daemon it started has
    gone, or refuses the launch's main process (``why``), so nothing says
    that it wrote the placeholders the launch's ranks took."""
    return RuntimeError(
        f"{_TAG} this launch asked for a parallel first start, and its daemon "
        f"(pid {_session['pid']}, log {_session['log']}) {why}. Its ranks hold "
        "placeholders it has not said it wrote, or stopped it and loaded from "
        "disk (their logs say which). Start it with ATOM_PRELOAD=1, or without "
        "ATOM_PRELOAD"
    )


def _stop(
    tell, rewrite: bool, why: str | None = None, undo: bool = False, closed=False
):
    """Have the launch's engines stop: nothing of them runs on the weights
    until `weights_in_use`. With ``why`` every request they have ends as that
    (the clients' error), and those that come after wait, or with ``closed``
    end as that too; with ``undo`` they undo what they did to the weights
    since their load (returned, for a `restore`). Raises if they cannot, or,
    with ``rewrite``, could not go on with other values."""
    replies = tell(
        WEIGHTS_STOPPED_CMD,
        rewrite=rewrite,
        abort=None if why is None else SERVER_ABORT_REASON + why,
        undo=undo,
        closed=closed,
    )
    if undo:
        return replies[0]["result"]  # every engine's runners undo the same
    if why is not None:
        ended = [reply["aborted"] for reply in replies]
        ran, waited = sum(n[0] for n in ended), sum(n[1] for n in ended)
        logger.warning(
            f"{_TAG} ended {ran + waited} request(s) ({ran} running, {waited} "
            f"waiting): {why}; new ones {'end as these' if closed else 'wait'}"
        )


def _held() -> dict | None:
    """This launch's session while it has its daemon's weights (None: not)."""
    return _session if _control is not None else None


def lost() -> str | None:
    """Why this launch's servers serve nothing more (None: they do): their
    weights were stopped, and the daemon that could put them to use has gone."""
    return _lost


class _Unanswered(ConnectionError):
    """The daemon took a request and went before it answered."""


def _ask(session: dict, request: dict, timeout: float | None = 10) -> dict:
    """What the launch's own daemon answers: another one may hold its GPUs
    by now, and is not this launch's to change."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(30)
        sock.connect(session["socket"])
        sock.settimeout(timeout)
        _send(sock, {"v": PROTOCOL, **request})
        try:
            return _recv(sock)
        except Exception as e:  # noqa: BLE001 - it had the request by then
            raise _Unanswered(repr(e)) from None


def change_weights(cmd: str, model: str | None, said: dict) -> list[str]:
    """Have this launch's daemon `stop` its weights, `load` the checkpoint at
    ``model`` into them, or `restore` them as their load left them (the API
    server's /model_weight routes): for every server that has them. Returns
    why it did not ([]: it did); ``said``: what else the daemon answered
    (`_Server._change`: what a restore did, whether the servers are stopped,
    ``failed`` for one not done after it began, ``busy`` while another one is
    under way), or ``unreachable``: it could not be asked."""
    what = f"{cmd} of {model}" if model else cmd
    logger.info(f"{_TAG} {what} asked for")
    started = time.monotonic()
    why = _change(cmd, model, said)
    took = f"{time.monotonic() - started:.0f}s"
    if why:
        # Refused or busy leaves everything as it was; ``failed`` does not.
        log = logger.error if said.get("failed") else logger.warning
        log(f"{_TAG} {what} not done ({took}): {why}")
    else:
        logger.info(f"{_TAG} {what} done ({took})")
    return why


def _change(cmd: str, model: str | None, said: dict) -> list[str]:
    session = _held()
    if session is None:
        return ["no weight cache daemon holds this server's weights (ATOM_PRELOAD)"]
    request = {"cmd": cmd, **({"model": model} if model else {})}
    try:
        reply = _ask(session, request, None)  # a load takes as long as loading
    except _Unanswered as e:
        # It may have stopped the servers, or begun to write: not a refusal.
        said.update(failed=True, stopped=_stopped, unfollowed=False)
        why = f"the daemon has gone before it answered ({e})"
        if _stopped:  # what becomes of it, its listener finds after this answer
            why += ": this server was stopped then, its health check tells the rest"
        return [why]
    except Exception as e:  # noqa: BLE001
        said["unreachable"] = True
        return [f"the daemon does not answer: {e!r}"]
    said.update(reply)
    return reply.get("why") or ([reply["error"]] if "error" in reply else [])


def server_state(said: dict) -> dict:
    """What a daemon says of the servers that have its weights (a ping's or
    a change's answer), under the names the routes give it."""
    return {
        "stopped": bool(said.get("stopped")),
        # A server could not go on with the weights as loaded and is stopped:
        # a load of that checkpoint has it try again.
        "server_not_resumed": bool(said.get("unfollowed")),
    }


def weights_status() -> dict | None:
    """What this launch's daemon holds (``error``: it does not answer); None:
    the launch has no daemon's."""
    session = _held()
    if session is None:
        return None
    path = session["paths"][0]
    try:
        said = _ask(session, {"cmd": "ping"})
    except Exception as e:  # noqa: BLE001 - gone, e.g. stopped with --force
        return {"error": f"the daemon does not answer: {e!r}"}
    state = daemon_state(path) or {}
    return {
        "model_path": state.get("model"),
        **server_state(said),
        "servers": said.get("clients", {}).get(os.path.basename(path), 0),
        "daemon_pid": state.get("daemon_pid"),
    }


# What a client whose request a stop ended is told.
_ENDED_BY_LOAD = "the server is loading other model weights, send the request again"
_ENDED_BY_RESTORE = "the server is restoring its model weights, send the request again"
_ENDED_BY_STOP = "the server's model weights are stopped until a load or a restore"
_ENDED_BY_LOSS = (
    "the server's model weights were stopped and their weight cache daemon has "
    "gone: the server serves nothing more until it is restarted"
)


def _listen(conn: socket.socket, tell) -> None:
    """Do what the daemon tells this launch, and answer why it could not."""
    global _stopped, _lost
    # Weights that changed, which its engines could not go on with: they are
    # told so again at the next `use`, whatever that one says.
    owed = False
    # In use until a restore's `undo` held it, with no stop done since.
    only_held = False
    while True:
        try:
            told = _recv(conn, limit=1 << 20)
        except Exception:  # noqa: BLE001 - the daemon has gone
            if _stopped and conn is _control and only_held:
                # No stop has reached this launch since: the daemon has
                # written nothing, and the weights are used again as they are.
                try:
                    tell(WEIGHTS_IN_USE_CMD, changed=owed)
                    _stopped = False
                    logger.warning(
                        f"{_TAG} the weight cache daemon has gone during a restore "
                        "that had written nothing: this server serves on, and its "
                        "weights can no longer be stopped, loaded or restored"
                    )
                except Exception as e:  # noqa: BLE001 - closed below instead
                    logger.error(f"{_TAG} this server could not go on: {e!r}")
            if _stopped and conn is _control:
                # Not resumed: a load may have written part of the weights.
                logger.error(
                    f"{_TAG} the weight cache daemon has gone while this server "
                    "was stopped: it serves nothing more, restart it"
                )
                _lost = _ENDED_BY_LOSS
                try:  # no request waits for weights that never come back
                    _stop(tell, False, _ENDED_BY_LOSS, closed=True)
                except Exception as e:  # noqa: BLE001 - its engines may be gone too
                    logger.error(f"{_TAG} its requests could not be ended: {e!r}")
            return
        stops, undone = told["event"] != "use", None
        # The checkpoint a stop is for, or the one the weights now are.
        model = told.get("load" if stops else "model")
        if told["event"] == "stop":
            what = f"a load of {model} starts" if model else "the weights are stopped"
            if told["restore"]:
                what = "a restore writes the weights again"
            logger.warning(
                f"{_TAG} {what}: this server ends the requests it has, and new "
                "ones wait until the weights are in use again"
            )
        try:
            if told["event"] == "undo":
                # A restore: held, with every request kept, and what its
                # engines did to the weights since their load undone.
                was, _stopped, only_held = _stopped, True, False
                undone = _stop(tell, False, undo=True)
                only_held = not was  # a stop before it may have written
            elif stops:
                # Until a `use` its engines follow; held no more, done or not.
                _stopped, only_held = True, False
                ended = _ENDED_BY_LOAD if model else _ENDED_BY_STOP
                _stop(tell, False, _ENDED_BY_RESTORE if told["restore"] else ended)
            else:
                owed = owed or told["changed"]
                tell(WEIGHTS_IN_USE_CMD, changed=owed)
                owed = _stopped = only_held = False
            why = None
        except Exception as e:  # noqa: BLE001 - told to the daemon
            why = str(e) or repr(e)  # never empty: that reads as done
        if why:
            logger.error(
                f"{_TAG} this server could not {'stop' if stops else 'go on'}: {why}"
            )
        elif not stops:
            logger.info(
                f"{_TAG} this server goes on"
                f"{f' with the weights of {model}' if model else ''}"
            )
        with contextlib.suppress(OSError):
            _send(conn, {"why": why, "undone": undone})


def _attach(
    sock: str, ranks: list[_Rank], launch: str, until_written: bool
) -> list[str]:
    """Ask the daemon at ``sock`` whether it serves ``launch``, and stay
    connected if it does. Returns why it does not ([]: it does).
    ``until_written``: asked for as long as the daemon says it writes its
    weights (a parallel first start), where any other gives up (`_answered`)."""
    global _control
    request = {
        "cmd": "attach",
        "v": PROTOCOL,
        "launch": launch,
        "who": f"pid {os.getpid()}",
        "keys": {os.path.basename(r.path): r.key for r in ranks},
    }

    def ask():
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            conn.settimeout(30)
            conn.connect(sock)
            _send(conn, request)
            reply = _recv(conn)
            conn.settimeout(None)
        except BaseException:
            conn.close()
            raise
        return conn, reply

    try:
        conn, reply = _answered(ask)
        while until_written and reply.get("changing"):
            conn.close()
            conn, reply = _answered(ask)
    except Exception as e:  # noqa: BLE001
        return [f"it does not answer: {e!r}"]
    if reply.get("fits"):
        _control = conn
        _placement.clear()
        _placement.update(reply.get("placement") or {})
        return []
    conn.close()
    return reply.get("why") or [reply.get("error") or "it does not start"]


def _stop_daemon(
    ranks: list[_Rank], held: dict, reasons: list[str], pid, launch: str
) -> None:
    """Stop what holds these GPUs and wait until their memory is free. Raises
    (_fail) when another launch's servers use it: they keep its weights in
    memory, so nothing else would fit."""
    holds = []
    try:
        for r in ranks:
            # Held: no server takes the weights between this and the stop.
            hold, why = _hold_unused(r.path, launch)
            holds.append(hold)
            if why:
                why = [why, "it would need a restart, since it cannot be used here:"]
                raise _fail("the launch", why + reasons, pid)
        try:
            # Read before any stop: one stop takes a daemon off all its GPUs.
            used = [vram_used(r.gpu) for r in ranks]
            stopped = [stop_daemon(r.path) for r in ranks]
            if any(stopped):  # else none held them any more: nothing to wait for
                for r, used0 in zip(ranks, used):
                    size = held[r.path].get("bytes") or 0
                    await_freed(lambda r=r: vram_used(r.gpu), used0, size, r.gpu)
        except Exception as e:  # noqa: BLE001 - it still holds the GPUs
            raise _fail(
                "the launch", [f"could not stop the daemon: {e}"], pid
            ) from None
    finally:
        for hold in holds:
            if hold is not None:
                hold.close()
