# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Incremental token shipping for LMCache MP transfers.

A transfer names its LMCache chunks by the request's token prefix, so every
save and load carries `token_ids[:end]`. The scheduler (`TokenShipper`) sends
only the tokens past what the workers already hold, as an `array('i')` slice
in a `ShippedTokens` that rides in `LMCacheReqMeta.token_ids`. Each worker
(`WorkerTokens`) appends it to its own `array('i')` copy of the request's
prefix (4 bytes a token).

A finished request's copy is dropped through the metadata's `token_drops`,
which counts as pending work (`has_drops`), so the drop is delivered even when
no transfer is left.

A transfer's LMCache key holds the whole prefix as a tuple of ints. With
`OFFLOAD_MP_KEY_TUPLE_REUSE`, each worker copy keeps that tuple from its last
transfer (`HeldTokens.prefix`) and extends it by the new tokens only, so a save
of a long prompt converts its new tokens, not the whole prompt, on the thread
that submits it (`key_tokens`).
"""

from __future__ import annotations

import threading
from array import array
from dataclasses import dataclass
from typing import Any

from atom.utils import envs

# Read once at import: fixed for the process, and every transfer asks it.
KEY_TUPLE_REUSE = envs.OFFLOAD_MP_KEY_TUPLE_REUSE


@dataclass(slots=True)
class ShippedTokens:
    """What one transfer ships in place of its token prefix ``[0, end)``."""

    # Prefix length the workers already hold for this request; `tokens`
    # continues it. 0 starts the request's copy over.
    base: int
    # The transfer covers tokens ``[0, end)``.
    end: int
    # Tokens ``[base, base + len(tokens))`` (an `array('i')` slice).
    tokens: Any


class TokenShipper:
    """Scheduler side: what each request's workers hold."""

    def __init__(self) -> None:
        # req id -> (the request, prefix length shipped). The request itself,
        # to tell a reused id from it.
        self._shipped: dict[Any, tuple[Any, int]] = {}
        self._drops: list = []

    def has_drops(self) -> bool:
        """Whether a finished request's worker copy still waits for a metadata
        to carry its drop."""
        return bool(self._drops)

    def take_drops(self) -> tuple:
        """Request ids whose worker copy goes with the metadata being built."""
        drops, self._drops = tuple(self._drops), []
        return drops

    def ship(self, seq: Any, end: int) -> ShippedTokens:
        entry = self._shipped.get(seq.id)
        base = 0
        if entry is not None:
            if entry[0] is seq:
                base = entry[1]
            else:
                self.drop(seq.id)  # a reused id: start its copy over
        new = max(base, end)
        self._shipped[seq.id] = (seq, new)
        return ShippedTokens(base, end, seq.token_ids[base:new])

    def drop(self, req_id: Any, seq: Any = None) -> None:
        """Forget `req_id`'s copy (with `seq`: only if it is that request's).
        The workers drop theirs with the next metadata (`take_drops`)."""
        entry = self._shipped.get(req_id)
        if entry is None or (seq is not None and entry[0] is not seq):
            return
        del self._shipped[req_id]
        self._drops.append(req_id)


class WorkerTokens:
    """Worker side: each request's prefix, rebuilt from its shipments."""

    # Finished requests' copies kept as seeds for the next requests' key tuples
    # (a conversation's next turn repeats the last one's prompt as its prefix).
    RECENT = 8

    def __init__(self) -> None:
        self._held: dict[Any, HeldTokens] = {}
        self._recent: list[HeldTokens] = []
        # Copies the last metadata started: their seeds go at the next one.
        self._fresh: list[HeldTokens] = []

    def _retire(self, copy: HeldTokens | None) -> None:
        if copy is not None and copy.has_prefix():
            self._recent.append(copy)
            del self._recent[: -self.RECENT]

    def resolve(self, metadata: Any) -> None:
        """Drop finished requests' copies, and replace each request's
        `ShippedTokens` with its token prefix (`TokenPrefix`, not a copy)."""
        held = self._held
        # Seeds serve a copy's first step only, so a copy that builds no key
        # (a rank that does not submit its saves) pins no other tuple.
        for copy in self._fresh:
            copy.drop_seeds()
        self._fresh = []
        seeds = None
        for req_id in getattr(metadata, "token_drops", ()) or ():
            self._retire(held.pop(req_id, None))
        for req in getattr(metadata, "requests", None) or ():
            shipped = req.token_ids
            if not isinstance(shipped, ShippedTokens):
                continue
            if shipped.base == 0:
                self._retire(held.get(req.req_id))
                if seeds is None:  # one snapshot for this metadata's new copies
                    # (tokens, tuple) pairs, compared only when a key is built;
                    # not the copies themselves, so no chain of copies stays alive.
                    # Without KEY_TUPLE_REUSE no copy keeps a tuple: none to seed.
                    seeds = (
                        tuple(
                            (c.tokens, c._prefix)
                            for c in (*self._recent, *held.values())
                            if c._prefix
                        )
                        if KEY_TUPLE_REUSE
                        else ()
                    )
                copy = held[req.req_id] = HeldTokens(seeds)
                if seeds:
                    self._fresh.append(copy)
            else:
                copy = held.get(req.req_id)
                # The scheduler starts a copy over only at base 0, so any
                # other length is a desync: chunk keys from it would name
                # the wrong KV.
                if copy is None or len(copy.tokens) != shipped.base:
                    raise RuntimeError(
                        f"LMCache MP token copy for {req.req_id!r} holds "
                        f"{0 if copy is None else len(copy.tokens)} tokens, the "
                        f"scheduler shipped from {shipped.base}"
                    )
            copy.tokens.extend(shipped.tokens)
            if len(copy.tokens) < shipped.end:
                raise RuntimeError(
                    f"LMCache MP token copy for {req.req_id!r} holds "
                    f"{len(copy.tokens)} tokens, the transfer needs {shipped.end}"
                )
            # No copy here: a rank builds the key's tuple only for a transfer
            # it submits (`key_tokens`).
            req.token_ids = TokenPrefix(copy, shipped.end)


class HeldTokens:
    """A worker's copy of one request's prefix: the shipped tokens
    (`array('i')`, only ever extended) and the tuple of the longest prefix a
    transfer has asked for (`prefix`). The tuple is extended by the new tokens,
    so the ints already in it are not converted again. A new copy's first tuple
    starts from the longest tuple of another copy (`seeds`: other requests in
    flight and recently finished ones) whose tokens are a prefix of its own,
    checked token by token (`array` comparison), so the same tuple is shared.
    Seeds are kept until the first key or the next metadata, whichever comes
    first (`WorkerTokens.resolve`)."""

    __slots__ = ("_lock", "_prefix", "_seeds", "tokens")

    def __init__(self, seeds: tuple[tuple[array, tuple[int, ...]], ...] = ()) -> None:
        self.tokens = array("i")
        self._prefix: tuple[int, ...] = ()
        self._seeds = seeds
        # Only `prefix` and `drop_seeds` take it, both on the switch's path.
        self._lock = threading.Lock() if KEY_TUPLE_REUSE else None

    def has_prefix(self) -> bool:
        return bool(self._prefix)

    def drop_seeds(self) -> None:
        with self._lock:
            self._seeds = ()

    def _seed(self, end: int) -> tuple[int, ...]:
        """The longest seed tuple of at most `end` tokens equal to ours."""
        best: tuple[int, ...] = ()
        mine = self.tokens
        for tokens, cand in self._seeds:
            n = len(cand)
            # The last token first: most other prompts differ there, and the
            # whole compare copies both prefixes.
            if (
                len(best) < n <= end
                and tokens[n - 1] == mine[n - 1]
                and tokens[:n] == mine[:n]
            ):
                best = cand
        self._seeds = ()
        return best

    def prefix(self, end: int) -> tuple[int, ...]:
        """The first `end` tokens as a tuple. The step thread and the transfer
        thread may both ask (loads and saves), hence the lock."""
        with self._lock:
            have = self._prefix
            if not have and self._seeds:
                have = self._prefix = self._seed(end)
            if end > len(have):
                have = self._prefix = have + tuple(self.tokens[len(have) : end])
            return have if end == len(have) else have[:end]


class TokenPrefix:
    """The first `end` tokens of a request's worker copy, not copied.

    The held array only grows past `end` (a reused request id gets a new
    copy), so reading its first `end` tokens later -- on the transfer thread,
    after newer shipments extended it -- sees the same tokens.
    """

    __slots__ = ("_copy", "_end")

    def __init__(self, copy: HeldTokens, end: int) -> None:
        self._copy = copy
        self._end = int(end)

    def __len__(self) -> int:
        return self._end

    def tolist(self) -> list[int]:
        return self._copy.tokens[: self._end].tolist()

    def as_tuple(self) -> tuple[int, ...]:
        return self._copy.prefix(self._end)


def token_list(token_ids: Any) -> list[int]:
    """The prefix as a list (a fresh one for a `TokenPrefix`)."""
    if isinstance(token_ids, list):
        return token_ids
    tolist = getattr(token_ids, "tolist", None)
    return tolist() if callable(tolist) else list(token_ids)


def key_tokens(token_ids: Any) -> tuple[int, ...] | list[int]:
    """What a transfer's `AtomMPTransferSpec.token_ids` gets. LMCache's key
    takes `tuple(spec.token_ids)`, which is the same tuple when it already is
    one: for a `TokenPrefix` the copy's cached tuple (`HeldTokens.prefix`),
    else the list `token_list` builds. Equal keys and equal encoded bytes
    either way (a tuple and a list of the same ints are one msgpack array).
    Without `OFFLOAD_MP_KEY_TUPLE_REUSE` always the list, so no copy keeps a
    tuple (`HeldTokens` then holds no prefix and seeds nothing)."""
    if KEY_TUPLE_REUSE and isinstance(token_ids, TokenPrefix):
        return token_ids.as_tuple()
    return token_list(token_ids)


__all__ = [
    "HeldTokens",
    "ShippedTokens",
    "TokenPrefix",
    "TokenShipper",
    "WorkerTokens",
    "key_tokens",
    "token_list",
]
