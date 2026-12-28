# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Prompts named by their LMCache chunk hashes instead of their tokens.

With ``lmcache.mp.client_chunk_hashes``, LMCache's ATOM adapters accept a
prompt's rolling blake3 chunk hashes in place of its token prefix
(``ACCEPTS_CALLER_CHUNK_HASHES``, LMCache/LMCache#6347). The scheduler hashes
each prompt once via ``lmcache.integration.atom.lmcache_chunk_hashes`` and
hands ``HashedPrompt`` slices to lookups, lock releases, saves and loads so
neither step metadata nor worker ranks re-ship or re-hash the prompt tokens.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger("atom")

CHUNK_HASH_BYTES = 32
_OPTION = "lmcache.mp.client_chunk_hashes"


@dataclass(frozen=True, slots=True)
class HashedPrompt:
    """A prompt prefix named by the rolling blake3 hashes of its complete chunks.

    ``len()`` is the prefix length in tokens, matching the token list it stands
    in for across scheduler and worker range checks.
    """

    num_tokens: int
    hashes: bytes

    def __len__(self) -> int:
        return self.num_tokens

    def prefix(self, end: int, chunk_size: int) -> bytes:
        """Concatenated chunk hashes covering complete chunks in ``[0, end)``."""
        if end < 0 or end > self.num_tokens:
            raise ValueError(
                f"hashed prompt prefix end {end} outside [0, {self.num_tokens}]"
            )
        want = (end // chunk_size) * CHUNK_HASH_BYTES
        if len(self.hashes) < want:
            raise ValueError(
                f"hashed prompt has {len(self.hashes)} hash bytes, need {want} "
                f"for [0, {end}) with chunk size {chunk_size}"
            )
        return self.hashes if len(self.hashes) == want else self.hashes[:want]


def chunk_hashes_enabled(extra: dict[str, Any], adapter: Any) -> bool:
    """Whether ATOM names prompts by caller-supplied LMCache chunk hashes.

    True when ``lmcache.mp.client_chunk_hashes`` is enabled and the installed
    LMCache adapter declares ``ACCEPTS_CALLER_CHUNK_HASHES``.
    """
    if extra.get(_OPTION) is not True:
        return False
    if getattr(adapter, "ACCEPTS_CALLER_CHUNK_HASHES", False):
        return True
    logger.warning(
        "%s is set but the installed LMCache ATOM adapter does not accept "
        "caller chunk hashes; LMCache MP lookups, saves and loads will carry "
        "token prefixes",
        _OPTION,
    )
    return False


def prompt_chunk_hashes(seq: Any, chunk_size: int, end: int | None = None) -> bytes:
    """Return rolling blake3 LMCache chunk hashes for complete chunks of ``seq``.

    Caches the growing chain on ``seq._lmcache_chunk_hashes`` so lookups, saves
    and loads all reuse one pass over the prompt tokens.
    """
    limit = int(seq.num_prompt_tokens) if end is None else int(end)
    num_chunks = max(0, limit) // chunk_size
    want = num_chunks * CHUNK_HASH_BYTES
    if want == 0:
        return b""
    cached = getattr(seq, "_lmcache_chunk_hashes", None)
    have = cached[1] if cached is not None and cached[0] == chunk_size else b""
    if len(have) >= want:
        return have if len(have) == want else have[:want]
    from lmcache.integration.atom import lmcache_chunk_hashes

    done_chunks = len(have) // CHUNK_HASH_BYTES
    tail = lmcache_chunk_hashes(
        seq.token_ids[done_chunks * chunk_size : num_chunks * chunk_size],
        chunk_size,
        have[-CHUNK_HASH_BYTES:] if done_chunks else None,
    )
    hashes = have + tail
    seq._lmcache_chunk_hashes = (chunk_size, hashes)
    return hashes


def hashed_prompt(seq: Any, chunk_size: int, end: int) -> HashedPrompt:
    """Build a ``HashedPrompt`` for ``seq.token_ids[:end]``."""
    return HashedPrompt(end, prompt_chunk_hashes(seq, chunk_size, end))


__all__ = [
    "CHUNK_HASH_BYTES",
    "HashedPrompt",
    "chunk_hashes_enabled",
    "hashed_prompt",
    "prompt_chunk_hashes",
]
