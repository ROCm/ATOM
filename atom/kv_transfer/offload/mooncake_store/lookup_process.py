# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The scheduler's Store lookups in a process of their own (``ATOM_STORE_LOOKUP_PROCESS``).

A lookup hashes the prompt, builds a key per chunk and rank and converts the
keys and the answers at the binding, all under the GIL, on a thread beside the
scheduler's. `ProcessStoreLookup` has a helper process do that: it sends the
prompt and takes the hit. The helper runs the same `_StoreLookup`. Until it is up,
once it is lost, and for a lookup that raises in it, the engine's process answers,
as without the switch.
"""

from __future__ import annotations

import importlib
import logging
import signal
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

from atom.kv_transfer.offload.kv_store.scheduler import prompt_chunk_hashes
from atom.kv_transfer.offload.mooncake_store.keys import DIGEST_BYTES
from atom.kv_transfer.offload.mooncake_store.scheduler import _StoreLookup

logger = logging.getLogger("atom")


class ProcessStoreLookup(_StoreLookup):
    """`_StoreLookup` answered by a helper process; itself, where that cannot.

    `AsyncStoreLookup` makes one lookup or renewal at a time, so one call at a
    time is on the pipe. What a lookup leaves for the scheduler, the prompt's
    chunk hashes and the state images found, is kept on this side.
    """

    def __init__(
        self,
        cfg: Any,
        *,
        backend: Callable[..., _StoreLookup] = _StoreLookup,
        **kwargs: Any,
    ) -> None:
        super().__init__(cfg, **kwargs)
        from atom.utils import get_mp_context

        ctx = get_mp_context()
        self._conn, helper_end = ctx.Pipe()
        self._is_up = False
        self._closed = False
        self.proc = ctx.Process(
            target=serve,
            args=(helper_end, backend, cfg, kwargs),
            name="store-lookup",
            daemon=True,
        )
        self.proc.start()
        helper_end.close()
        logger.info("Mooncake Store lookups run in process %d", self.proc.pid)

    def lookup(self, seq: Any, lookup_id: str | None = None) -> int | None:
        probe = self.image_probe
        call = self._call(
            "lookup",
            _prompt(seq, self._chunk_tokens, probe is not None),
            lookup_id,
            None if probe is None else probe.snapshot(),
        )
        if call is None:
            return super().lookup(seq, lookup_id)
        hit, seq._kv_store_chunk_hashes, images = call
        if hit is not None and probe is not None and lookup_id is not None:
            self._keep_found_images(lookup_id, images)
        return hit

    def renew(self, seq: Any, start: int, end: int) -> int:
        return self.renew_keys(self.renew_key_snapshot(seq, start, end))

    def renew_key_snapshot(self, seq: Any, start: int, end: int) -> tuple:
        """What `renew_keys` takes: the helper builds the keys, off the hashes."""
        hashes = prompt_chunk_hashes(seq, self._chunk_tokens)
        chunks = SimpleNamespace(
            num_prompt_tokens=len(hashes) // DIGEST_BYTES * self._chunk_tokens,
            _kv_store_chunk_hashes=hashes,
        )
        return chunks, start, end

    def renew_keys(self, keys: tuple) -> int:
        held = self._call("renew", *keys)
        return super().renew(*keys) if held is None else held[0]

    def _call(self, kind: str, *args: Any) -> tuple | None:
        """The helper's answer; None where this process has to answer itself.

        Raises:
            RuntimeError: This is closed.
        """
        if self._conn is None:
            return None
        try:
            if not self._is_up:
                # Its imports can take many seconds, a lookup waits for two.
                if not self._conn.poll():
                    return None
                self._conn.recv()
                self._is_up = True
            self._conn.send((kind, args, _tainted(self)))
            answer, tainted = self._conn.recv()
        except (EOFError, OSError) as exc:
            if self._closed:
                raise RuntimeError("the Mooncake Store lookups are closed") from exc
            self._conn = None
            logger.error(
                "Mooncake Store offload: the lookup process %d is gone (%r); "
                "lookups run in the engine's process from now on",
                self.proc.pid,
                exc,
            )
            return None
        _taint(self, tainted)
        return answer

    def close(self) -> None:
        self._closed = True
        # Killed, not asked: it may be inside a master RPC that hangs.
        self.proc.kill()
        super().close()


def _tainted(lookups: _StoreLookup) -> list[int]:
    return [i for i, pool in enumerate(lookups._pools) if pool.tainted]


def _taint(lookups: _StoreLookup, pools: list[int]) -> None:
    """A Store one process saw tainted is so for the scheduler's life in both."""
    for index in pools:
        lookups._pools[index].tainted = True


def _prompt(seq: Any, chunk_tokens: int, has_probe: bool) -> SimpleNamespace:
    """The fields of `seq` a lookup reads. The tokens stay behind when the
    chunk hashes are known and no state image is looked for."""
    num_prompt = int(seq.num_prompt_tokens)
    hashes = getattr(seq, "_kv_store_chunk_hashes", None)
    return SimpleNamespace(
        token_ids=seq.token_ids[:num_prompt] if has_probe or hashes is None else None,
        num_tokens=int(seq.num_tokens),
        num_prompt_tokens=num_prompt,
        cache_seed=seq.cache_seed,
        _kv_store_chunk_hashes=hashes,
    )


def _lookup(backend: _StoreLookup, seq: Any, lookup_id: str | None, probe: Any):
    backend.image_probe = probe
    hit = backend.lookup(seq, lookup_id)
    return hit, seq._kv_store_chunk_hashes, backend.take_found_images(lookup_id)


def _renew(backend: _StoreLookup, chunks: Any, start: int, end: int):
    return (backend.renew(chunks, start, end),)


_CALLS = {"lookup": _lookup, "renew": _renew}


def serve(conn: Any, backend: Callable[..., _StoreLookup], cfg: Any, kwargs: dict):
    """The helper process: answer calls until the engine's end of the pipe is gone."""
    from atom.utils import enable_orphan_reaping, set_process_title

    enable_orphan_reaping()
    set_process_title("store-lookup")
    # Ctrl-C reaches the whole group; the engine ends this process.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    lookups = backend(cfg, **kwargs)
    # What an image probe needs, before the first one comes in a call.
    importlib.import_module("atom.kv_transfer.offload.mooncake_store.state_tier")
    conn.send("up")
    while True:
        try:
            kind, args, tainted = conn.recv()
        except EOFError:
            return
        _taint(lookups, tainted)
        try:
            answer = _CALLS[kind](lookups, *args)
        except Exception:
            logger.exception("Mooncake Store: a %s failed in its process", kind)
            answer = None  # the engine asks itself
        conn.send((answer, _tainted(lookups)))
