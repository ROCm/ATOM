# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Prehashed LMCache saves of the M3 offload layout, with LMCache stood in for.

The scheduler, the worker and the GPU connector are the production classes
(``prehashed_save_support`` runs the connector's two device steps on the
host). LMCache's lookup client, token database, transport and engine are
stand-ins carrying what those classes read. The same paths run against the
installed LMCache in ``tests/test_lmcache_prehashed_parity.py``.
"""

import gc
import itertools
import json
import weakref
from types import SimpleNamespace

import pytest
import torch
from prehashed_save_support import (
    BLOCK,
    BLOCK_BYTES,
    CHUNK,
    WORLD,
    Fence,
    HostBlockConnector,
    Prompt,
    block_bytes,
    m3_scheduler,
    m3_worker,
)

from atom.kv_transfer.disaggregation.types import (
    ConnectorCompletion,
    SaveOperationId,
    SaveSourceGroupId,
)
from atom.kv_transfer.offload._offload_common import CACHE_SALT_TAG
from atom.kv_transfer.offload.dense.connector import (
    DENSE_PAGE_SOURCE_QUIESCENT_CHANNEL,
    DENSE_PAGE_SOURCE_SAFE_CHANNEL,
    DENSE_PAGE_STORE_CHANNEL,
)
from atom.kv_transfer.offload.metadata import SaveSpec
from atom.kv_transfer.offload.prehashed import PrehashedReqMeta


class _TokenDatabase:
    """Stands in for LMCache's ``ChunkedTokenDatabase``: the prefix-chained
    hashes of a prompt's chunks, its short last chunk among them with
    ``save_unfull_chunk``."""

    def __init__(self, save_unfull_chunk=False, hash_type=int) -> None:
        self.save_unfull_chunk = save_unfull_chunk
        self.hash_type = hash_type
        self.prompts_hashed = 0

    def process_tokens(self, tokens, make_key=True):
        assert isinstance(tokens, list) and not make_key
        self.prompts_hashed += 1
        end = len(tokens)
        if not self.save_unfull_chunk:
            end -= end % CHUNK
        prefix = 0
        for start in range(0, end, CHUNK):
            prefix = hash((prefix, tuple(tokens[start : start + CHUNK])))
            yield start, min(start + CHUNK, end), self.hash_type(prefix)


def _chunk_hashes(seq, save_unfull_chunk=False) -> list[int]:
    chunks = _TokenDatabase(save_unfull_chunk).process_tokens(
        list(seq.token_ids), make_key=False
    )
    return [chunk_hash for _start, _end, chunk_hash in chunks]


class _Transport:
    """Stands in for the lookup client's transport: each rank's hit, as bytes.
    No hits is a transport that failed."""

    world_size = WORLD

    def __init__(self, hits) -> None:
        self.hits = list(hits)
        self.sent: list = []

    def send_and_recv_all(self, message):
        self.sent.append(message)
        return [hit.to_bytes(4, "big") for hit in self.hits]


class _LookupClient:
    """Stands in for LMCache's in-process ``LMCacheLookupClient``."""

    def __init__(
        self,
        config,
        *,
        hits=(3 * CHUNK,) * WORLD,
        blending=False,
        save_unfull_chunk=False,
        hash_type=int,
    ) -> None:
        self.config = config
        self.token_database = _TokenDatabase(save_unfull_chunk, hash_type)
        self.transport = _Transport(hits)
        self.enable_blending = blending
        self.reqs_status: dict = {}
        self.token_lookups: list = []

    def lookup(self, token_ids, lookup_id, request_configs=None):
        self.token_lookups.append((list(token_ids), lookup_id, request_configs))
        return 2 * CHUNK

    def clear_lookup_status(self, lookup_id) -> None:
        self.reqs_status.pop(lookup_id, None)


class _WrappedLookupClient:
    """Stands in for a wrapper LMCache puts around its client (hit limit,
    chunk statistics): it answers ``lookup`` and shows nothing of the client."""

    def __init__(self, _config) -> None:
        self.token_lookups: list = []

    def lookup(self, token_ids, lookup_id, request_configs=None):
        self.token_lookups.append((list(token_ids), lookup_id, request_configs))
        return 2 * CHUNK

    def clear_lookup_status(self, lookup_id) -> None:
        pass


def _scheduler(
    monkeypatch, *, kv_events=False, hash_seed="0", client=_LookupClient, **client_args
):
    """The M3 scheduler and the lookup client its constructor was handed."""
    made = []

    def make_client(config, _metadata):
        made.append(client(config, **client_args))
        return made[0]

    lmcache_config = SimpleNamespace(chunk_size=CHUNK, enable_kv_events=kv_events)
    scheduler = m3_scheduler(
        monkeypatch, lmcache_config, make_client, hash_seed=hash_seed
    )
    return scheduler, made[0]


class _Engine:
    """Stands in for ``LMCacheEngine``.

    ``store`` numbers the chunks it is handed as LMCache's does (a token
    save's from its mask's first True, a hash save's from 0), allocates one
    object a chunk and forwards its other arguments to the GPU connector.
    """

    def __init__(self, gpu_connector) -> None:
        self.gpu_connector = gpu_connector
        self.calls: list = []
        self.stored: list = []
        self.unpinned: list = []
        self.error = None

    def store(self, tokens=None, hashes=None, offsets=None, mask=None, **kwargs):
        self.calls.append(
            SimpleNamespace(
                tokens=tokens, hashes=hashes, offsets=offsets, mask=mask, kwargs=kwargs
            )
        )
        if self.error is not None:
            raise self.error
        if hashes is not None:
            ends = list(itertools.accumulate(offsets))
            starts = [end - offset for end, offset in zip(ends, offsets, strict=True)]
        else:
            starts = list(range(int((~mask).sum()), len(tokens), CHUNK))
            ends = [start + CHUNK for start in starts]
        objects = [
            SimpleNamespace(
                tensor=torch.zeros(CHUNK // BLOCK * BLOCK_BYTES, dtype=torch.uint8)
            )
            for _ in starts
        ]
        self.gpu_connector.batched_from_gpu(objects, starts, ends, **kwargs)
        self.stored += [obj.tensor for obj in objects]

    def lookup_unpin(self, lookup_id) -> None:
        self.unpinned.append(lookup_id)


@pytest.fixture
def worker():
    built = m3_worker(_Engine)
    yield built
    built.close()


def _chunk_bytes(block_ids) -> list[int]:
    return torch.cat([block_bytes(block_id) for block_id in block_ids]).tolist()


@pytest.mark.parametrize("cache_seed", [-1, 42])
def test_a_lookup_and_its_saves_ship_the_prompts_chunk_hashes(
    monkeypatch, worker, cache_seed
):
    scheduler, client = _scheduler(
        monkeypatch, hits=[4 * CHUNK, 3 * CHUNK, 5 * CHUNK, 3 * CHUNK]
    )
    seq = Prompt(6 * CHUNK + 3, cache_seed=cache_seed)
    table = seq.block_table
    hashes = _chunk_hashes(seq)
    salt = {CACHE_SALT_TAG: str(cache_seed)} if cache_seed >= 0 else None

    # The lookup: LMCache's message, of the prompt's hashes. The hit is what
    # the rank holding least holds.
    assert scheduler.get_num_new_matched_tokens(seq) == (3 * CHUNK, True)
    assert client.transport.sent == [
        [hashes, [CHUNK] * 6, "7", json.dumps(salt) if salt else ""]
    ]
    assert client.reqs_status == {"7": 3 * CHUNK}
    assert client.token_lookups == []

    # The save past the hit: the hashes of the chunks it adds, and no token.
    scheduler.update_state_after_alloc(seq)
    seq.num_cached_tokens = 5 * CHUNK
    metadata = scheduler.build_connector_meta()
    (request,) = metadata.requests
    operation = request.save_operation
    assert isinstance(request, PrehashedReqMeta)
    assert request.token_ids == []
    assert request.save_chunk_hashes == tuple(hashes[3:5])
    assert request.save_spec.skip_leading_tokens == 3 * CHUNK

    # The worker: one hash-keyed store behind the fence of the step.
    fences = []
    monkeypatch.setattr(
        torch.cuda, "Event", lambda: fences.append(Fence()) or fences[-1]
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: "forward stream")
    worker.start_load_kv(metadata)
    worker.wait_for_requests([seq.id])
    (fence,) = fences
    engine = worker._engine
    (call,) = engine.calls
    assert (call.tokens, call.mask) == (None, None)
    assert (call.hashes, call.offsets) == (hashes[3:5], [CHUNK] * 2)
    assert call.kwargs == {
        "range_base": 3 * CHUNK,
        "slot_mapping": (),
        "block_ids": table,
        "req_id": "7",
        "producer_event": fence,
        **({"request_configs": salt} if salt else {}),
    }
    assert (fence.recorded_on, fence.host_waits) == ("forward stream", 1)

    # The GPU connector read those chunks where they sit in the prompt.
    connector = engine.gpu_connector
    assert connector.producer_waits == [fence]
    assert connector.packed == [
        (4 * CHUNK, 5 * CHUNK, table[8:10]),
        (3 * CHUNK, 4 * CHUNK, table[6:8]),
    ]
    assert [chunk.tolist() for chunk in engine.stored] == [
        _chunk_bytes(table[6:8]),
        _chunk_bytes(table[8:10]),
    ]
    output = worker.get_finished()
    assert output.finished_saving == {operation}
    assert output.connector_completions == {
        ConnectorCompletion(
            DENSE_PAGE_SOURCE_SAFE_CHANNEL,
            SaveSourceGroupId(operation, ((4 * CHUNK, 5 * CHUNK),)),
            True,
        ),
        ConnectorCompletion(
            DENSE_PAGE_SOURCE_SAFE_CHANNEL,
            SaveSourceGroupId(operation, ((3 * CHUNK, 4 * CHUNK),)),
            True,
        ),
        ConnectorCompletion(DENSE_PAGE_STORE_CHANNEL, operation, True),
        ConnectorCompletion(DENSE_PAGE_SOURCE_QUIESCENT_CHANNEL, operation, True),
    }
    assert engine.unpinned == ["7"]

    # The next save of the request: the next chunk's hash, nothing hashed again.
    scheduler.process_completions(output)
    seq.num_cached_tokens = 6 * CHUNK
    (request,) = scheduler.build_connector_meta().requests
    assert request.save_chunk_hashes == (hashes[5],)
    assert request.save_spec.skip_leading_tokens == 5 * CHUNK
    assert client.token_database.prompts_hashed == 1


class _TrackedHash:
    """A chunk hash a test can watch being released: an int takes no weak
    reference."""

    def __init__(self, value: int) -> None:
        self.value = value

    def __eq__(self, other) -> bool:
        return self.value == getattr(other, "value", other)

    def __hash__(self) -> int:
        return hash(self.value)


def test_a_requests_hashes_are_released_with_its_sequence(monkeypatch):
    scheduler, client = _scheduler(
        monkeypatch, hits=[0] * WORLD, hash_type=_TrackedHash
    )
    seq = Prompt(4 * CHUNK, seed=1)
    assert scheduler.get_num_new_matched_tokens(seq) == (0, False)
    (message,) = client.transport.sent
    first_hashes = [chunk_hash.value for chunk_hash in message[0]]
    assert first_hashes == _chunk_hashes(seq)
    held = weakref.ref(message[0][0])

    scheduler.request_finished(seq)
    scheduler.build_connector_meta()  # the step that dispatches the lookup's unpin
    client.transport.sent.clear()
    del message, seq
    gc.collect()
    assert held() is None

    # The request id, reused by another prompt, is asked about that prompt.
    seq = Prompt(4 * CHUNK, seed=2)
    scheduler.get_num_new_matched_tokens(seq)
    assert client.transport.sent[0][0] == _chunk_hashes(seq)
    assert client.transport.sent[0][0] != first_hashes


@pytest.mark.parametrize(
    "scheduler_args",
    [
        pytest.param({"blending": True}, id="blending"),
        pytest.param({"kv_events": True}, id="kv-events"),
        pytest.param({"hash_seed": None}, id="hash-seed-unset"),
        pytest.param({"hash_seed": "random"}, id="hash-seed-random"),
        pytest.param({"client": _WrappedLookupClient}, id="wrapped-client"),
    ],
)
def test_lookups_and_saves_ship_tokens_where_prehashing_is_off(
    monkeypatch, scheduler_args
):
    scheduler, client = _scheduler(monkeypatch, **scheduler_args)
    seq = Prompt(4 * CHUNK + 1)
    tokens = list(seq.token_ids)

    assert scheduler.get_num_new_matched_tokens(seq) == (2 * CHUNK, True)
    assert client.token_lookups == [(tokens, "7", None)]
    scheduler.update_state_after_alloc(seq)
    seq.num_cached_tokens = 4 * CHUNK
    (request,) = scheduler.build_connector_meta().requests
    assert request.save_chunk_hashes is None
    assert request.token_ids == tokens[: 4 * CHUNK]
    assert request.save_spec.skip_leading_tokens == 2 * CHUNK


def test_saves_ship_tokens_without_a_lookup_client(monkeypatch):
    def no_lookup_server(_config, _metadata):
        raise RuntimeError("no lookup server")

    scheduler = m3_scheduler(
        monkeypatch, SimpleNamespace(chunk_size=CHUNK), no_lookup_server
    )
    seq = Prompt(2 * CHUNK)

    assert scheduler.get_num_new_matched_tokens(seq) == (0, False)
    scheduler.update_state_after_alloc(seq)
    seq.num_cached_tokens = 2 * CHUNK
    (request,) = scheduler.build_connector_meta().requests
    assert request.save_chunk_hashes is None
    assert request.token_ids == list(seq.token_ids)


def test_a_prompt_shorter_than_a_chunk_is_a_miss_with_nothing_sent(monkeypatch):
    scheduler, client = _scheduler(monkeypatch)

    assert scheduler.get_num_new_matched_tokens(Prompt(CHUNK - 1)) == (0, False)
    assert client.transport.sent == []
    assert client.token_lookups == []


def test_a_lookup_no_rank_answered_is_the_clients_miss(monkeypatch):
    # `LMCacheLookupClient.lookup` answers 0 when its transport failed.
    scheduler, client = _scheduler(monkeypatch, hits=[])

    assert scheduler._tier_lookup(Prompt(2 * CHUNK), "7") == 0
    assert len(client.transport.sent) == 1
    assert client.reqs_status == {}


def test_a_lookup_some_ranks_answered_is_no_answer(monkeypatch):
    scheduler, client = _scheduler(monkeypatch, hits=[2 * CHUNK] * (WORLD - 1))
    seq = Prompt(3 * CHUNK)

    with pytest.raises(RuntimeError, match=f"{WORLD - 1} of {WORLD} ranks answered"):
        scheduler._tier_lookup(seq, "7")
    assert scheduler.get_num_new_matched_tokens(seq) == (0, False)
    assert client.reqs_status == {}


def test_a_short_last_chunk_is_looked_up_and_never_saved(monkeypatch):
    # With LMCache's `save_unfull_chunk` its lookup also asks about the
    # prompt's short last chunk, which no save of this layout stores.
    scheduler, client = _scheduler(
        monkeypatch, hits=[0] * WORLD, save_unfull_chunk=True
    )
    seq = Prompt(2 * CHUNK + 3)
    hashes = _chunk_hashes(seq, save_unfull_chunk=True)

    assert scheduler.get_num_new_matched_tokens(seq) == (0, False)
    assert client.transport.sent == [[hashes, [CHUNK, CHUNK, 3], "7", ""]]
    scheduler.update_state_after_alloc(seq)
    seq.num_cached_tokens = 2 * CHUNK + 3
    (request,) = scheduler.build_connector_meta().requests
    assert request.save_chunk_hashes == tuple(hashes[:2])


@pytest.mark.parametrize(
    "saved, aligned",
    [
        pytest.param(CHUNK + BLOCK, 3 * CHUNK, id="starts-inside-a-chunk"),
        pytest.param(0, 2 * CHUNK + BLOCK, id="ends-inside-a-chunk"),
        pytest.param(2 * CHUNK, 7 * CHUNK, id="past-the-hashed-prompt"),
    ],
)
def test_a_range_that_is_not_whole_prompt_chunks_ships_tokens(
    monkeypatch, saved, aligned
):
    # The layout's save loop emits whole chunks of the prompt. Any other range
    # takes the token path, whose worker floors it.
    scheduler, _client = _scheduler(monkeypatch)
    seq = Prompt(6 * CHUNK + 3)

    request = scheduler._build_save_request(
        seq, saved, aligned, SaveOperationId(7, 0), seq.block_table, False
    )
    assert request.save_chunk_hashes is None
    assert request.token_ids == list(seq.token_ids[:aligned])
    assert request.save_spec.skip_leading_tokens == saved


def _prehashed_save(hashes, skip):
    return PrehashedReqMeta(
        req_id=7,
        token_ids=[],
        block_ids=[100 + index for index in range(12)],
        save_spec=SaveSpec(skip_leading_tokens=skip),
        save_operation=SaveOperationId(7, 3),
        save_chunk_hashes=hashes,
    )


@pytest.mark.parametrize("why", ["no-fence", "store-raises", "starts-inside-a-chunk"])
def test_a_prehashed_save_that_fails_reports_a_failed_store(worker, why):
    engine = worker._engine
    skip = 2 * CHUNK + (BLOCK if why == "starts-inside-a-chunk" else 0)
    request = _prehashed_save((11, 22), skip)
    if why == "store-raises":
        engine.error = RuntimeError("pack failed")

    # As the save pool runs it.
    worker._guard(
        "save",
        worker._do_save_req,
        request,
        producer_event=None if why == "no-fence" else Fence(),
    )

    assert len(engine.calls) == (1 if why == "store-raises" else 0)
    assert engine.stored == []
    output = worker.get_finished()
    assert output.finished_saving == {request.save_operation}
    assert output.connector_completions == {
        ConnectorCompletion(DENSE_PAGE_STORE_CHANNEL, request.save_operation, False)
    }


def test_a_save_that_ships_tokens_takes_the_token_path(worker):
    tokens = list(range(3 * CHUNK))
    request = PrehashedReqMeta(
        req_id=7,
        token_ids=tokens,
        block_ids=[100 + index for index in range(6)],
        save_spec=SaveSpec(skip_leading_tokens=CHUNK),
        save_operation=SaveOperationId(7, 0),
    )

    worker._do_save_req(request, producer_event=Fence())

    engine = worker._engine
    (call,) = engine.calls
    assert call.tokens.tolist() == tokens
    assert call.mask.tolist() == [False] * CHUNK + [True] * 2 * CHUNK
    assert call.hashes is None
    assert set(call.kwargs) == {"block_ids", "req_id", "producer_event"}
    assert engine.gpu_connector.packed == [
        (2 * CHUNK, 3 * CHUNK, [104, 105]),
        (CHUNK, 2 * CHUNK, [102, 103]),
    ]


def test_block_connector_reads_a_hash_keyed_stores_chunks_from_their_base():
    reported = []
    connector = HostBlockConnector(reported.append)
    table = [100 + index for index in range(12)]
    objects = [
        SimpleNamespace(tensor=torch.zeros(2 * BLOCK_BYTES, dtype=torch.uint8))
        for _ in range(2)
    ]
    # As LMCache's hash-keyed `store` hands two chunks over: numbered from 0,
    # with the slot mapping it was given.
    starts, ends = [0, CHUNK], [CHUNK, 2 * CHUNK]
    operation = SaveOperationId(7, 1)

    with connector.track_save_source(operation):
        connector.batched_from_gpu(
            objects,
            starts,
            ends,
            block_ids=table,
            range_base=3 * CHUNK,
            slot_mapping=torch.empty(0, dtype=torch.long),
        )

    assert connector.packed == [
        (4 * CHUNK, 5 * CHUNK, table[8:10]),
        (3 * CHUNK, 4 * CHUNK, table[6:8]),
    ]
    assert [obj.tensor.tolist() for obj in objects] == [
        _chunk_bytes(table[6:8]),
        _chunk_bytes(table[8:10]),
    ]
    assert reported == [
        SaveSourceGroupId(operation, ((4 * CHUNK, 5 * CHUNK),)),
        SaveSourceGroupId(operation, ((3 * CHUNK, 4 * CHUNK),)),
    ]
    # LMCache keeps its lists for the put that follows.
    assert (starts, ends) == ([0, CHUNK], [CHUNK, 2 * CHUNK])
