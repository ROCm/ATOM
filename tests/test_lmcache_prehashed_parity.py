# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Prehashed LMCache saves of the M3 offload layout against the installed LMCache.

``tests/test_offload_prehashed_save.py`` runs the same scheduler and worker
with LMCache stood in for. Here the lookup client, its token database and the
engine are LMCache's, so what those stand-ins assume of LMCache is checked
against it: the lookup message, the keys a hash-keyed ``store`` writes, where
it numbers its chunks from, and how it ends a save it cuts short.

Three things are replaced: the OS pinned arena (ordinary CPU memory, as in
``test_lmcache_raw_bytes_lifecycle``), the ZMQ hop of a lookup (the message
goes to the engine as ``LMCacheLookupServer`` hands it over) and the GPU
connector's two device steps (``prehashed_save_support``).
"""

import itertools
import json
import uuid
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("lmcache", reason="the installed LMCache is what these compare")

from lmcache.v1 import memory_management
from lmcache.v1.cache_engine import LMCacheEngineBuilder
from lmcache.v1.config import LMCacheEngineConfig
from lmcache.v1.lookup_client.lmcache_lookup_client import LMCacheLookupClient
from lmcache.v1.metadata import LMCacheMetadata
from lmcache.v1.pin_monitor import PinMonitor
from prehashed_save_support import (
    BLOCK,
    BLOCK_BYTES,
    CHUNK,
    Fence,
    Prompt,
    block_bytes,
    m3_scheduler,
    m3_worker,
)

from atom.kv_transfer.disaggregation.types import ConnectorCompletion, SaveOperationId
from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload._offload_common import (
    CACHE_SALT_TAG,
    build_offload_engine,
    tier_cache_salt,
    tier_lookup_kwargs,
)
from atom.kv_transfer.offload.chunked_scheduler import (
    DENSE_PAGE_STORE_CHANNEL,
    ChunkedOffloadSchedulerBase,
)
from atom.kv_transfer.offload.hybrid.m3.connector import M3OffloadScheduler
from atom.kv_transfer.offload.metadata import LoadSpec
from atom.kv_transfer.offload.prehashed import PrehashedReqMeta


class _EngineTransport:
    """Stands in for the ZMQ hop of a lookup: each message goes to the engine
    as ``LMCacheLookupServer`` hands it over, and its answer comes back as that
    server sends it."""

    world_size = 1

    def __init__(self, engine) -> None:
        self.engine = engine
        self.sent: list = []

    def send_and_recv_all(self, message):
        self.sent.append(message)
        hashes, offsets, lookup_id, request_configs = message
        hit = self.engine.lookup(
            hashes=hashes,
            offsets=offsets,
            lookup_id=lookup_id,
            pin=True,
            request_configs=json.loads(request_configs) if request_configs else None,
        )
        return [hit.to_bytes(4, "big")]

    def close(self) -> None:
        pass


@pytest.fixture
def tier(monkeypatch):
    """``tier(**lmcache_options)`` builds one rank of the tier: an LMCache
    engine under the M3 worker, and the M3 scheduler looking it up through
    LMCache's lookup client."""
    arenas = []
    ranks = []

    def allocate_arena(size, *args, **kwargs):
        arenas.append(torch.empty(size, dtype=torch.uint8, device="cpu"))
        return arenas[-1]

    monkeypatch.setattr(memory_management, "_allocate_cpu_memory", allocate_arena)
    monkeypatch.setattr(
        memory_management, "_free_cpu_memory", lambda arena, *args, **kwargs: None
    )
    PinMonitor.GetOrCreate(
        LMCacheEngineConfig.from_defaults(local_cpu=True, cache_policy="LRU")
    )

    def build(**lmcache_options):
        name = f"atom-prehashed-parity-{uuid.uuid4().hex}"
        config = LMCacheEngineConfig.from_defaults(
            chunk_size=CHUNK,
            local_cpu=True,
            max_local_cpu_size=0.01,
            **lmcache_options,
        )
        metadata = LMCacheMetadata(
            model_name=name,
            world_size=1,
            local_world_size=1,
            worker_id=0,
            local_worker_id=0,
            kv_dtype=torch.uint8,
            kv_shape=(1, 2, CHUNK, 1, 1),
            chunk_size=CHUNK,
            engine_id=name,
        )
        monkeypatch.setattr(offcfg, "build_lmcache_metadata", lambda *_args: metadata)
        worker = m3_worker(
            lambda connector: build_offload_engine(
                SimpleNamespace(pipeline_parallel_size=1),
                engine_id=name,
                block_size=BLOCK,
                bytes_per_block=BLOCK_BYTES,
                gpu_connector_factory=lambda _config, _metadata: connector,
                world=1,
                rank=0,
                cfg=config,
            )[0]
        )
        engine = worker._engine
        rank = SimpleNamespace(
            name=name,
            worker=worker,
            engine=engine,
            connector=engine.gpu_connector,
            transport=_EngineTransport(engine),
        )
        ranks.append(rank)

        def make_client(client_config, client_metadata):
            rank.client = LMCacheLookupClient(
                client_config, client_metadata, rank.transport
            )
            return rank.client

        rank.scheduler = m3_scheduler(
            monkeypatch, config, make_client, metadata=metadata
        )
        return rank

    yield build
    for rank in ranks:
        rank.worker.close()
        LMCacheEngineBuilder.destroy(rank.name)
    PinMonitor.DestroyInstance()


def _save_request(scheduler, seq, saved, aligned, *, as_tokens=False):
    """The save of ``seq``'s tokens ``[saved, aligned)`` as the M3 scheduler
    builds it, or, ``as_tokens``, as the dense scheduler under it does."""
    build = (
        ChunkedOffloadSchedulerBase._build_save_request
        if as_tokens
        else M3OffloadScheduler._build_save_request
    )
    request = build(
        scheduler,
        seq,
        saved,
        aligned,
        SaveOperationId(seq.id, saved),
        seq.block_table,
        False,
    )
    assert (request.save_chunk_hashes is None) == as_tokens
    return request


@pytest.mark.parametrize("cache_seed", [-1, 42], ids=["text", "salted"])
@pytest.mark.parametrize("save_unfull_chunk", [False, True])
def test_a_lookup_from_hashes_is_lmcaches_lookup_of_the_tokens(
    tier, cache_seed, save_unfull_chunk
):
    rank = tier(save_unfull_chunk=save_unfull_chunk)
    scheduler, engine = rank.scheduler, rank.engine
    seq = Prompt(4 * CHUNK + 3, cache_seed=cache_seed)
    rank.worker._do_save_req(
        _save_request(scheduler, seq, 0, 3 * CHUNK, as_tokens=True),
        producer_event=Fence(),
    )

    # The token path: LMCache's client hashes the prompt's tokens and sends.
    by_tokens = ChunkedOffloadSchedulerBase._tier_lookup(scheduler, seq, "7")
    engine.lookup_unpin("7")
    rank.client.reqs_status.clear()
    # The scheduler sends from the hashes it keeps on the sequence.
    by_hashes = scheduler._tier_lookup(seq, "7")
    engine.lookup_unpin("7")

    token_message, hash_message = rank.transport.sent
    assert hash_message == token_message
    # With `save_unfull_chunk` LMCache also asks about the short last chunk.
    short_last_chunk = [3] if save_unfull_chunk else []
    assert hash_message[1] == [CHUNK] * 4 + short_last_chunk
    assert by_hashes == by_tokens == 3 * CHUNK
    assert rank.client.reqs_status == {"7": 3 * CHUNK}


@pytest.mark.parametrize("cache_seed", [-1, 42], ids=["text", "salted"])
def test_chunks_saved_as_hashes_extend_the_prefix_lmcache_finds_by_tokens(
    tier, monkeypatch, cache_seed
):
    rank = tier()
    scheduler, worker, engine = rank.scheduler, rank.worker, rank.engine
    seq = Prompt(6 * CHUNK + 3, cache_seed=cache_seed)
    tokens = list(seq.token_ids)
    salt = tier_lookup_kwargs(seq)

    # The prompt's first three chunks, stored by a save that ships tokens.
    worker._do_save_req(
        _save_request(scheduler, seq, 0, 3 * CHUNK, as_tokens=True),
        producer_event=Fence(),
    )
    worker.get_finished()

    # The scheduler's lookup, from the prompt's hashes, finds them, and its
    # next save ships the two chunks past them as their hashes.
    assert scheduler.get_num_new_matched_tokens(seq) == (3 * CHUNK, True)
    scheduler.update_state_after_alloc(seq)
    seq.num_cached_tokens = 5 * CHUNK
    metadata = scheduler.build_connector_meta()
    (request,) = metadata.requests
    assert request.token_ids == []
    assert len(request.save_chunk_hashes) == 2
    monkeypatch.setattr(torch.cuda, "Event", Fence)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: "forward stream")
    worker.start_load_kv(metadata)
    worker.wait_for_requests([seq.id])
    stored = ConnectorCompletion(DENSE_PAGE_STORE_CHANNEL, request.save_operation, True)
    assert stored in worker.get_finished().connector_completions

    # LMCache, asked by tokens, holds the five chunks as one prefix, under
    # this prompt's salt alone.
    assert engine.lookup(tokens=tokens, **salt) == 5 * CHUNK
    other_salt = {CACHE_SALT_TAG: "another prompt"}
    assert engine.lookup(tokens=tokens, request_configs=other_salt) == 0

    # A load by tokens restores each chunk's blocks: the hash-saved chunks
    # were read from where they sit in the prompt.
    source = seq.block_table[: 5 * CHUNK // BLOCK]
    target = [200 + index for index in range(len(source))]
    load = PrehashedReqMeta(
        req_id=8,
        token_ids=tokens[: 5 * CHUNK],
        block_ids=target,
        load_spec=LoadSpec(hbm_cached_tokens=0, lmcache_cached_tokens=5 * CHUNK),
        cache_salt=tier_cache_salt(seq),
    )
    worker._do_load_req(load)
    assert worker.get_finished().finished_loading == {8}
    for source_block, target_block in zip(source, target, strict=True):
        assert torch.equal(
            rank.connector.blocks[target_block], block_bytes(source_block)
        )


def _refusing_call(allocate, refused: int):
    """``StorageManager.allocate`` refusing its ``refused``-th call, as it
    does when the CPU tier is under memory pressure."""
    calls = itertools.count(1)

    def allocate_or_refuse(*args, **kwargs):
        return None if next(calls) == refused else allocate(*args, **kwargs)

    return allocate_or_refuse


@pytest.mark.parametrize(
    "cut_short, stored_chunks, packed",
    [
        # `store` stops at the first chunk its storage refuses and keeps the
        # chunks before it.
        pytest.param(
            "refused-allocation",
            3,
            [(2 * CHUNK, 3 * CHUNK), (CHUNK, 2 * CHUNK)],
            id="refused-allocation",
        ),
        # An unhealthy engine's `store` returns before it reads anything.
        pytest.param("unhealthy", 1, [], id="unhealthy"),
    ],
)
def test_a_save_lmcache_cuts_short_ends_as_its_token_save_does(
    tier, monkeypatch, cut_short, stored_chunks, packed
):
    rank = tier()
    worker, engine, connector = rank.worker, rank.engine, rank.connector

    def save(seq, as_tokens):
        """Chunk 0 of ``seq`` stored whole, then a save of chunks 1-4 that
        LMCache cuts short: the prefix the tier then holds, the ranges the
        save read, and whether it reported a store."""
        first = _save_request(rank.scheduler, seq, 0, CHUNK, as_tokens=as_tokens)
        worker._do_save_req(first, producer_event=Fence())
        worker.get_finished()
        connector.packed.clear()
        request = _save_request(
            rank.scheduler, seq, CHUNK, 5 * CHUNK, as_tokens=as_tokens
        )
        with monkeypatch.context() as patch:
            if cut_short == "unhealthy":
                patch.setattr(engine, "is_healthy", lambda: False)
            else:
                storage = engine.storage_manager
                patch.setattr(storage, "allocate", _refusing_call(storage.allocate, 3))
            worker._guard("save", worker._do_save_req, request, producer_event=Fence())
        stored = ConnectorCompletion(
            DENSE_PAGE_STORE_CHANNEL, request.save_operation, True
        )
        return (
            engine.lookup(tokens=list(seq.token_ids)),
            [(start, end) for start, end, _blocks in connector.packed],
            stored in worker.get_finished().connector_completions,
        )

    hash_outcome = save(Prompt(5 * CHUNK, req_id=7, seed=1), as_tokens=False)
    token_outcome = save(Prompt(5 * CHUNK, req_id=8, seed=2), as_tokens=True)
    assert hash_outcome == token_outcome == (stored_chunks * CHUNK, packed, True)
