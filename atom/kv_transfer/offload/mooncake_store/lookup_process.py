# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Run scheduler Store lookups in a helper process with isolated Python state.

The parent retains request identity and state-image snapshots. Native clients
are constructed lazily in the helper. Losing the helper produces an unanswered
lookup and allows a later restart.
"""

from __future__ import annotations

import itertools
import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from multiprocessing.connection import Connection
from types import SimpleNamespace
from typing import Any

from atom.kv_transfer.offload.kv_store.scheduler import (
    StoreLookupBase,
    prompt_chunk_hashes,
)
from atom.kv_transfer.offload.mooncake_store.keys import DIGEST_BYTES
from atom.kv_transfer.offload.mooncake_store.scheduler import (
    _FOUND_IMAGES_CAP,
    _PoolLookups,
    _StoreLookup,
)

logger = logging.getLogger("atom")
_START_TIMEOUT_S = 120.0
_RESTART_INTERVAL_S = 10.0
_POLL_S = 1.0
_STATS = (
    "lookups",
    "uneven_lookups",
    "stranded_objects",
    "renewed_images",
    "renew_images_lost",
)


class StoreLookupProcessError(RuntimeError):
    """A helper failed to start or could not complete its round trip."""


def _prompt(seq: Any, probe: bool, chunk_tokens: int) -> SimpleNamespace:
    n = int(seq.num_prompt_tokens)
    cached = getattr(seq, "_kv_store_chunk_hashes", None)
    expected = n // chunk_tokens * DIGEST_BYTES
    if not isinstance(cached, bytes) or len(cached) != expected:
        cached = None
    return SimpleNamespace(
        id=seq.id,
        token_ids=seq.token_ids[:n] if cached is None or probe else None,
        num_tokens=int(seq.num_tokens) if probe else n,
        num_prompt_tokens=n,
        cache_seed=getattr(seq, "cache_seed", None),
        prompt_hash_chain=getattr(seq, "prompt_hash_chain", None) if probe else None,
        _kv_store_chunk_hashes=cached,
    )


def _chunks(seq: Any, chunk_tokens: int) -> SimpleNamespace:
    hashes = prompt_chunk_hashes(seq, chunk_tokens)
    return SimpleNamespace(
        id=seq.id,
        num_prompt_tokens=len(hashes) // DIGEST_BYTES * chunk_tokens,
        _kv_store_chunk_hashes=hashes,
    )


class RemoteStoreLookup(_StoreLookup):
    """Keep the current Store lookup API while executing RPCs in a child."""

    def __init__(
        self,
        cfg: Any,
        *,
        namespace: str,
        world: int,
        chunk_tokens: int,
        backend: Callable[..., _StoreLookup] = _StoreLookup,
    ) -> None:
        StoreLookupBase.__init__(
            self, namespace=namespace, world=world, chunk_tokens=chunk_tokens
        )
        self._cfg = cfg
        # Parent mirrors never own native clients or per-pool executors.
        self._pools = [_PoolLookups(pool) for pool in cfg.store_masters()]
        self._next_warning_at: dict[str, float] = {}
        self.image_probe = None
        self._found_images: OrderedDict[str, list[int]] = OrderedDict()
        self._found_lock = threading.Lock()
        self.renewed_images = 0
        self.renew_images_lost = 0
        self._next_image_warning_at = 0.0
        self._backend = backend
        self._kwargs = {
            "namespace": namespace,
            "world": world,
            "chunk_tokens": chunk_tokens,
        }
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._conn: Connection | None = None
        self._probe_sent = None
        self._start_after = 0.0
        self._calls = itertools.count()
        self._closed = False
        self._child_stats = dict.fromkeys(_STATS, 0)

    def lookup(self, seq: Any, lookup_id: str | None = None) -> int | None:
        # A failed call must not leave state-image evidence from an earlier
        # request lifecycle. Publish the new snapshot only after validation.
        seq._store_found_images = ()
        if lookup_id is not None:
            with self._found_lock:
                self._found_images.pop(lookup_id, None)
        answer = self._call(
            "lookup",
            _prompt(seq, self.image_probe is not None, self._chunk_tokens),
            lookup_id,
        )
        hit, hashes, found = answer
        if isinstance(hashes, bytes):
            expected = int(seq.num_prompt_tokens) // self._chunk_tokens * DIGEST_BYTES
            if len(hashes) != expected:
                raise StoreLookupProcessError("helper returned an invalid digest count")
            seq._kv_store_chunk_hashes = hashes
        # Clear stale state on an unanswered lookup too. Admission cannot reuse
        # an earlier request lifecycle's image snapshot.
        seq._store_found_images = tuple(found)
        if lookup_id is not None:
            with self._found_lock:
                self._found_images[lookup_id] = list(found)
                self._found_images.move_to_end(lookup_id)
                while len(self._found_images) > _FOUND_IMAGES_CAP:
                    self._found_images.popitem(last=False)
        return hit

    def renew(
        self, seq: Any, start: int, end: int, images: tuple[str, ...] = ()
    ) -> int:
        try:
            return self._call(
                "renew", _chunks(seq, self._chunk_tokens), start, end, tuple(images)
            )
        except StoreLookupProcessError as exc:
            self._warn_lost("renewal", exc)
            return 0

    def renew_keys(self, keys: tuple[str, ...]) -> int:
        return self._call("renew_keys", tuple(keys)) if keys else 0

    def renew_key_codes(self, keys: tuple[str, ...]) -> tuple[int | None, ...] | None:
        if not keys:
            return ()
        answer = self._call("renew_key_codes", tuple(keys))
        return None if answer is None else tuple(answer)

    def _pools_to_ask(self) -> list[_PoolLookups]:
        # Inherited keep builds its keys in the parent's keeper thread. Its
        # availability check must never initialize a native client here.
        now = time.monotonic()
        return [
            pool
            for pool in self._pools
            if not pool.tainted and now >= pool.paused_until
        ]

    def close(self) -> None:
        self._closed = True
        proc = self._proc
        if proc is not None and proc.poll() is None:
            proc.kill()
        if self._lock.acquire(timeout=2 * _POLL_S):
            try:
                self._drop()
            finally:
                self._lock.release()

    def _call(self, kind: str, *args: Any) -> Any:
        with self._lock:
            if self._closed:
                raise StoreLookupProcessError("the Store lookup process is closed")
            conn = self._conn if self._conn is not None else self._start()
            ident = next(self._calls)
            try:
                if self.image_probe is not self._probe_sent:
                    conn.send((None, "probe", (self.image_probe,)))
                    self._probe_sent = self.image_probe
                conn.send((ident, kind, args))
                while not conn.poll(_POLL_S):
                    if self._proc is None or self._proc.poll() is not None:
                        raise EOFError("the helper exited")
                answered, ok, value, state = conn.recv()
                if answered != ident:
                    raise EOFError(f"answer {answered} to call {ident}")
                self._mirror(state)
            except Exception as exc:
                self._drop()
                raise StoreLookupProcessError(
                    f"the Store lookup process is gone ({exc!r})"
                ) from exc
        if not ok:
            raise RuntimeError(f"the Store lookup process failed a {kind} ({value})")
        return value

    def _start(self) -> Connection:
        if self._closed or time.monotonic() < self._start_after:
            raise StoreLookupProcessError("the Store lookup process is not running")
        ours, theirs = socket.socketpair()
        conn = Connection(ours.detach())
        code = (
            f"import sys; sys.path[:] = {sys.path!r}; "
            f"from {__name__} import serve; serve({theirs.fileno()})"
        )
        try:
            try:
                proc = subprocess.Popen(
                    [sys.executable, "-c", code], pass_fds=(theirs.fileno(),)
                )
                self._proc = proc
            finally:
                theirs.close()
            if self._closed:
                raise EOFError("closed during helper startup")
            tainted = tuple(self.tainted_pools())
            conn.send((self._backend, self._cfg, self._kwargs, tainted))
            if not conn.poll(_START_TIMEOUT_S):
                raise EOFError(f"not serving after {_START_TIMEOUT_S:.0f}s")
            started, detail = conn.recv()
            if started != "ready" or self._closed:
                raise EOFError(detail)
        except Exception as exc:
            conn.close()
            self._drop()
            raise StoreLookupProcessError(
                f"the Store lookup process did not start ({exc})"
            ) from exc
        self._conn, self._probe_sent = conn, None
        self._child_stats = dict.fromkeys(_STATS, 0)
        logger.info("Mooncake Store scheduler lookups run in process %d", proc.pid)
        return conn

    def _drop(self) -> None:
        proc, conn, self._proc, self._conn = self._proc, self._conn, None, None
        self._start_after = time.monotonic() + _RESTART_INTERVAL_S
        if proc is not None:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        if conn is not None:
            conn.close()

    def _mirror(self, state: tuple) -> None:
        tainted, paused, stats = state
        if len(paused) != len(self._pools):
            raise ValueError("helper returned a different pool count")
        if any(not 0 <= index < len(self._pools) for index in tainted):
            raise ValueError("helper returned an invalid pool index")
        current = {name: int(stats.get(name, 0)) for name in _STATS}
        if any(current[name] < self._child_stats[name] for name in _STATS):
            raise ValueError("helper counters decreased without a restart")
        # Validate the entire response before adding deltas, so a malformed
        # response cannot partially update the parent counters.
        for index in tainted:
            self._pools[index].tainted = True
        for pool, until in zip(self._pools, paused):
            pool.paused_until = until
        for name in _STATS:
            setattr(
                self,
                name,
                getattr(self, name) + current[name] - self._child_stats[name],
            )
        self._child_stats = current

    def _warn_lost(self, what: str, exc: Exception) -> None:
        now = time.monotonic()
        if now >= self._next_warning_at.get("", 0.0):
            self._next_warning_at[""] = now + 60.0
            logger.warning("Mooncake Store %s unanswered (%s)", what, exc)


def _lookup(backend: _StoreLookup, prompt: Any, lookup_id: str | None):
    hit = backend.lookup(prompt, lookup_id)
    found = backend.take_found_images(lookup_id) if lookup_id is not None else []
    if hit is None:
        found = []
    return hit, getattr(prompt, "_kv_store_chunk_hashes", None), tuple(found)


_CALLS = {
    "lookup": _lookup,
    "renew": lambda backend, *args: backend.renew(*args),
    "renew_keys": lambda backend, keys: backend.renew_keys(keys),
    "renew_key_codes": lambda backend, keys: backend.renew_key_codes(keys),
}


def serve(fd: int) -> None:
    from atom.utils import set_process_title

    set_process_title("store-lookup")
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    conn = Connection(fd)
    try:
        backend_class, cfg, kwargs, tainted = conn.recv()
        backend = backend_class(cfg, **kwargs)
        for index in tainted:
            backend._pools[index].tainted = True
        conn.send(("ready", os.getpid()))
    except BaseException as exc:  # noqa: BLE001 - report startup failure to parent
        try:
            conn.send(("failed", repr(exc)))
        finally:
            os._exit(1)
    while True:
        try:
            ident, kind, args = conn.recv()
        except (EOFError, OSError):
            os._exit(0)
        if kind == "probe":
            backend.image_probe = args[0]
            continue
        try:
            ok, value = True, _CALLS[kind](backend, *args)
        except Exception as exc:  # noqa: BLE001 - propagate backend errors over IPC
            ok, value = False, repr(exc)
        state = (
            tuple(backend.tainted_pools()),
            tuple(pool.paused_until for pool in backend._pools),
            {name: getattr(backend, name, 0) for name in _STATS},
        )
        try:
            conn.send((ident, ok, value, state))
        except (EOFError, OSError):
            os._exit(0)
