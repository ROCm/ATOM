# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Tests for LMCache MP chunk-hash mode and LMCache >= 0.5.9 compatibility."""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from atom.kv_transfer.offload.mp import chunk_hashes, deployment
from atom.kv_transfer.offload.mp import lookup as mp_lookup
from atom.kv_transfer.offload.mp.chunk_hashes import (
    CHUNK_HASH_BYTES,
    HashedPrompt,
    chunk_hashes_enabled,
    hashed_prompt,
    prompt_chunk_hashes,
)
from atom.kv_transfer.offload.mp.metadata import MPReqMeta
from atom.kv_transfer.offload.mp.worker import LMCacheMPConnector


def _fake_hashes(tokens, chunk_size, prev=None):
    out = bytearray()
    state = prev or (b"\x00" * CHUNK_HASH_BYTES)
    n = len(tokens) // chunk_size
    for i in range(n):
        chunk = bytes(t % 256 for t in tokens[i * chunk_size : (i + 1) * chunk_size])
        h = (bytes([i + 1, state[0]]) + chunk)[:CHUNK_HASH_BYTES].ljust(
            CHUNK_HASH_BYTES, b"\xaa"
        )
        out.extend(h)
        state = h
    return bytes(out)


def _install_fake_lmcache_hasher(monkeypatch, calls):
    mod = types.ModuleType("lmcache.integration.atom")

    def fake_lmcache_chunk_hashes(tokens, chunk_size, prev=None):
        calls.append((list(tokens), chunk_size, prev))
        return _fake_hashes(tokens, chunk_size, prev)

    mod.lmcache_chunk_hashes = fake_lmcache_chunk_hashes
    monkeypatch.setitem(sys.modules, "lmcache.integration.atom", mod)


def test_hashed_prompt_prefix_and_validation():
    h = b"A" * CHUNK_HASH_BYTES + b"B" * CHUNK_HASH_BYTES
    hp = HashedPrompt(num_tokens=600, hashes=h)
    assert len(hp) == 600
    assert hp.prefix(512, 256) == h
    assert hp.prefix(256, 256) == b"A" * CHUNK_HASH_BYTES
    assert hp.prefix(0, 256) == b""
    with pytest.raises(ValueError):
        hp.prefix(601, 256)


def test_prompt_chunk_hashes_caches_and_extends_incrementally(monkeypatch):
    calls = []
    _install_fake_lmcache_hasher(monkeypatch, calls)
    seq = SimpleNamespace(token_ids=list(range(16)), num_prompt_tokens=16)

    h1 = prompt_chunk_hashes(seq, chunk_size=4, end=8)
    assert len(h1) == 2 * CHUNK_HASH_BYTES
    assert len(calls) == 1
    assert calls[0] == (list(range(8)), 4, None)

    # Reading a prefix hits the cache without re-hashing.
    assert prompt_chunk_hashes(seq, chunk_size=4, end=4) == h1[:CHUNK_HASH_BYTES]
    assert len(calls) == 1

    # Extending only hashes the newly covered chunks chained from the last hash.
    h2 = prompt_chunk_hashes(seq, chunk_size=4, end=16)
    assert len(h2) == 4 * CHUNK_HASH_BYTES
    assert h2[: 2 * CHUNK_HASH_BYTES] == h1
    assert len(calls) == 2
    assert calls[1] == (list(range(8, 16)), 4, h1[-CHUNK_HASH_BYTES:])


def test_chunk_hashes_enabled_warns_when_adapter_lacks_support(caplog):
    old_adapter = SimpleNamespace()
    new_adapter = SimpleNamespace(ACCEPTS_CALLER_CHUNK_HASHES=True)

    assert chunk_hashes_enabled({}, new_adapter) is False
    assert (
        chunk_hashes_enabled({"lmcache.mp.client_chunk_hashes": True}, new_adapter)
        is True
    )
    with caplog.at_level("WARNING", logger=chunk_hashes.logger.name):
        assert (
            chunk_hashes_enabled({"lmcache.mp.client_chunk_hashes": True}, old_adapter)
            is False
        )
    assert "does not accept caller chunk hashes" in caplog.text


class _Future:
    def __init__(self, value=None):
        self.value = value

    def query(self):
        return True

    def result(self, timeout=None):
        return self.value


def test_lookup_client_async_and_sync_with_hashed_prompt_and_token_status():
    """Adapters with ACCEPTS_CALLER_CHUNK_HASHES send chunk_hashes on lookup and
    free_lookup_locks, and return matched tokens (not chunks) from
    query_prefetch_status."""
    keys = []
    freed = []
    submitted = []

    class _Client:
        def lookup(self, key, tp_size):
            keys.append((key, tp_size))
            return _Future(None)

        def query_prefetch_status(self, request_id):
            # Returns matched tokens directly (LMCache >= 0.5.8 #5886).
            return _Future(512)

    class _Adapter:
        ACCEPTS_CALLER_CHUNK_HASHES = True
        lmcache_tokens_per_chunk = 256

        def __init__(self):
            self._client = _Client()
            self._parallel = SimpleNamespace(tp_size=2)
            self._pending_lookups = set()
            self._lookup_results = {}

        def _create_key(
            self,
            token_ids,
            start,
            end,
            request_id,
            worker_id,
            chunk_hashes=None,
        ):
            return SimpleNamespace(
                token_ids=token_ids,
                start=start,
                end=end,
                request_id=request_id,
                chunk_hashes=chunk_hashes,
            )

        def maybe_submit_lookup_request(self, request_id, token_ids, chunk_hashes=None):
            submitted.append((request_id, token_ids, chunk_hashes))
            self._lookup_results[request_id] = 256

        def check_lookup_result(self, request_id):
            return self._lookup_results.get(request_id)

        def free_lookup_locks(
            self, token_ids, start, end, request_id, chunk_hashes=None
        ):
            freed.append((token_ids, start, end, request_id, chunk_hashes))

        def cleanup_lookup_result(self, request_id):
            self._pending_lookups.discard(request_id)
            self._lookup_results.pop(request_id, None)

        def salt_session(self, request_id, salt):
            pass

    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_rank=0, server_instance_id="s")
    )
    adapter = _Adapter()
    client = mp_lookup._MPLookupClient(
        adapter, config=cfg, timeout=5.0, poll_interval=0.01
    )

    h = b"\x11" * CHUNK_HASH_BYTES + b"\x22" * CHUNK_HASH_BYTES
    hp = HashedPrompt(num_tokens=512, hashes=h)

    # Async path: submits chunk_hashes, interprets status=512 as 512 tokens.
    assert client.submit(hp, "r1") is True
    assert keys[0][0].token_ids == ()
    assert keys[0][0].chunk_hashes == h
    assert client.lookup(hp, "r1") == 512

    # prepare_retrieve frees [0, 256) with the prefix hash only.
    client.prepare_retrieve("r1", start=256, end=512)
    assert freed[-1][0] == ()
    assert freed[-1][1:3] == (0, 256)
    assert freed[-1][4] == h[:CHUNK_HASH_BYTES]

    # Sync path: passes chunk_hashes directly.
    hp2 = HashedPrompt(num_tokens=256, hashes=h[:CHUNK_HASH_BYTES])
    assert client.lookup(hp2, "r2") == 256
    assert submitted[-1][1] == ()
    assert submitted[-1][2] == h[:CHUNK_HASH_BYTES]


def test_worker_spec_prompt_fields_uses_chunk_hashes_without_tokens():
    worker = object.__new__(LMCacheMPConnector)
    worker.chunk_size = 256
    h = b"\x01" * CHUNK_HASH_BYTES + b"\x02" * CHUNK_HASH_BYTES
    req = MPReqMeta(
        req_id="req1",
        token_ids=HashedPrompt(num_tokens=512, hashes=h),
        block_ids=[0, 1],
    )
    fields = worker._spec_prompt_fields(req, 512)
    assert fields == {"token_ids": [], "chunk_hashes": h}
    assert worker._spec_prompt_fields(req, 256) == {
        "token_ids": [],
        "chunk_hashes": h[:CHUNK_HASH_BYTES],
    }


def test_mp_storage_config_falls_back_when_inprocess_lmcache_missing(monkeypatch):
    def missing(_kvc):
        raise ModuleNotFoundError(
            "No module named 'lmcache.v1.config'", name="lmcache.v1.config"
        )

    monkeypatch.setattr(deployment.offcfg, "build_lmcache_config", missing)
    cfg = SimpleNamespace(
        kv_transfer_config={"kv_connector_extra_config": {"lmcache.chunk_size": 512}}
    )
    resolved = deployment._mp_storage_config(cfg)
    assert resolved.chunk_size == 512


def test_salted_transfer_spec_reuses_base_with_cache_salt():
    @dataclass
    class _BaseWithSalt:
        token_ids: list[int]
        block_ids: list[list[int]]
        start: int = 0
        end: int = 0
        chunk_hashes: bytes | None = None
        cache_salt: str = ""

    assert deployment._salted_transfer_spec(_BaseWithSalt) is _BaseWithSalt


def test_hashed_prompt_helper(monkeypatch):
    calls = []
    _install_fake_lmcache_hasher(monkeypatch, calls)
    seq = SimpleNamespace(token_ids=list(range(10)), num_prompt_tokens=10)
    hp = hashed_prompt(seq, chunk_size=4, end=8)
    assert isinstance(hp, HashedPrompt)
    assert len(hp) == 8
    assert len(hp.hashes) == 2 * CHUNK_HASH_BYTES
