# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The conformance kit run against ATOM's in-repo LMCache backend.

The server stand-in is a fake of LMCache's ATOM adapters: futures the
harness finishes, a transport it can break, and the registration it records.
Run twice: against an LMCache whose ``EngineGroupInfo`` carries the TP
factors (it places TP itself), and against an older one (the backend folds
replicated ranks).
"""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass, field

import pytest

from atom.kv_transfer.offload.mp import _lmcache_backend as lmc_backend
from atom.kv_transfer.offload.mp import api, conformance
from atom.kv_transfer.offload.mp.conformance import checks

CHUNK = 16


class _Future:
    """An LMCache messaging future the harness finishes."""

    def __init__(self) -> None:
        self.done = False
        self.value = None
        self.error: BaseException | None = None
        self.ranges: list[tuple[int, int]] = []

    def query(self) -> bool:
        if self.error is not None:
            raise self.error
        return self.done

    def result(self, timeout=None):
        if self.error is not None:
            raise self.error
        return self.value

    def take_completed_ranges(self):
        ranges, self.ranges = self.ranges, []
        return ranges


class _Client:
    """The scheduler adapter's request client."""

    def __init__(self) -> None:
        self.lookups: list[str] = []
        self.ack: dict[str, _Future] = {}
        self.status: dict[str, _Future] = {}

    def lookup(self, key, tp_size):
        session = key["request_id"]
        self.lookups.append(session)
        self.ack[session] = future = _Future()
        return future

    def query_prefetch_status(self, session):
        self.status[session] = future = _Future()
        return future


class _SchedulerAdapter:
    lmcache_tokens_per_chunk = CHUNK

    def __init__(self) -> None:
        self._client = _Client()
        self._parallel = types.SimpleNamespace(tp_size=1)
        self._pending_lookups: set[str] = set()
        self._lookup_results: dict[str, int] = {}
        self.salts: dict[str, str] = {}
        self.freed: dict[str, list[tuple[int, int]]] = {}
        self.closed = False

    def _create_key(self, token_ids, start, end, request_id, worker_id):
        return {"request_id": request_id, "end": end}

    def salt_session(self, session, salt):
        self.salts[session] = salt

    def free_lookup_locks(self, *, token_ids, start, end, request_id):
        self.freed.setdefault(request_id, []).append((start, end))

    def cleanup_lookup_result(self, session):
        self._pending_lookups.discard(session)
        self._lookup_results.pop(session, None)

    def end_session(self, session):
        self.salts.pop(session, None)

    def shutdown(self):
        self.closed = True


@dataclass
class _Spec:
    token_ids: list
    block_ids: list
    start: int = 0
    end: int = 0
    cache_salt: str = ""


class _WorkerAdapter:
    lmcache_tokens_per_chunk = CHUNK
    ACCEPTS_RECORDED_PRODUCER_EVENTS = True

    def __init__(self) -> None:
        self.registered = None
        self.sent: list[tuple[_Future, _Spec]] = []
        self.fail_next = False
        # LMCache keeps the last future until its next submission.
        self.last: _Future | None = None
        self.closed = False

    def register_kv_caches(self, tensors, *, engine_group_infos):
        self.registered = (tensors, list(engine_group_infos))

    def _submit(self, spec):
        if self.fail_next:
            self.fail_next = False
            raise ConnectionError("transport closed")
        future = _Future()
        self.sent.append((future, spec))
        self.last = future
        return future

    def submit_store_request(self, session, spec, event, **kwargs):
        return self._submit(spec)

    def submit_store_request_with_chunk_events(self, session, spec, event, **kwargs):
        return self._submit(spec)

    def submit_retrieve_request(self, session, spec, event, **kwargs):
        return self._submit(spec)

    def shutdown(self):
        # LMCache's shutdown waits for every submitted operation to reach a
        # terminal state, then forgets them.
        for future, _ in self.sent:
            if future is not None:
                future.done = True
        self.last = None
        self.closed = True


@dataclass
class _InRepoHarness:
    places_tp: bool
    schedulers: list = field(default_factory=list)
    workers: list = field(default_factory=list)

    @property
    def _scheduler(self) -> _SchedulerAdapter:
        return self.schedulers[-1]

    def make_lookup(self):
        adapter = _SchedulerAdapter()
        self.schedulers.append(adapter)
        return lmc_backend.LMCacheLookupBackend(adapter)

    def make_transfer(
        self,
        *,
        world_size=1,
        worker_id=0,
        tp_replicas=1,
        dcp_shards=1,
        native_state=None,
    ):
        adapter = _WorkerAdapter()
        self.workers.append(adapter)
        return lmc_backend.LMCacheTransferBackend(
            adapter,
            parallel=api.ParallelView(
                world_size=world_size, worker_id=worker_id, tp_size=world_size
            ),
            tp_replicas=tp_replicas,
            dcp_shards=dcp_shards,
            native_state=native_state,
            places_tp=self.places_tp,
        )

    def fence(self):
        return object()

    def lookups_sent(self, session):
        return self._scheduler._client.lookups.count(session)

    def ack(self, session, *, fail=False):
        future = self._scheduler._client.ack[session]
        if fail:
            future.error = ConnectionError("lookup lost")
        future.done = True

    def answer(self, session, hit_chunks, *, fail=False):
        future = self._scheduler._client.status[session]
        if fail:
            future.error = ConnectionError("status lost")
        future.value = hit_chunks
        future.done = True

    def released(self, session):
        return self._scheduler.freed.get(session, [])

    def _sent(self, handle):
        for adapter in self.workers:
            for future, spec in adapter.sent:
                if future is handle.future:
                    return future, spec
        raise AssertionError("handle not sent by any worker")

    def complete(self, handle, *, ok=True, ranges=()):
        future, _ = self._sent(handle)
        future.ranges = list(ranges)
        future.value = ok
        future.done = True

    def sent_block_ids(self, handle):
        return self._sent(handle)[1].block_ids

    def fail_next_submit(self):
        self.workers[-1].fail_next = True

    def release_backend_references(self):
        for adapter in self.workers:
            adapter.last = None
            # The kit holds the handles; the record of what was sent is the
            # harness's own and goes too.
            adapter.sent = [(None, spec) for _, spec in adapter.sent]

    def server_submitters(self, world_size, tp_replicas, dcp_shards):
        if not self.places_tp:
            return None
        return lmc_backend._lmcache_kv_worker_ids(world_size, tp_replicas, dcp_shards)


@pytest.fixture(params=[True, False], ids=["lmcache_places_tp", "older_lmcache"])
def harness(request, monkeypatch):
    places_tp = request.param

    @dataclass(frozen=True)
    class EngineGroupInfo:
        engine_group_id: int
        layer_indices: tuple = ()
        tokens_per_block: int = 0
        sw_size_tokens: int = -1
        extra_object_group_tag: int = 0
        recurrent_state: bool = False

    @dataclass(frozen=True)
    class PlacingEngineGroupInfo(EngineGroupInfo):
        tp_replicas: int = 1
        dcp_shards: int = 1

    def get_kv_worker_ids(world_size, tp_replicas, dcp_shards):
        return [
            first + shard
            for first in range(0, world_size, tp_replicas)
            for shard in range(dcp_shards)
        ]

    modules = {
        name: types.ModuleType(name)
        for name in (
            "lmcache",
            "lmcache.integration",
            "lmcache.integration.atom",
            "lmcache.v1",
            "lmcache.v1.common",
            "lmcache.v1.common.group_view",
            "lmcache.v1.distributed",
            "lmcache.v1.distributed.api",
        )
    }
    for name, module in modules.items():
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    modules["lmcache.integration.atom"].AtomMPTransferSpec = _Spec
    modules["lmcache.v1.common.group_view"].EngineGroupInfo = (
        PlacingEngineGroupInfo if places_tp else EngineGroupInfo
    )
    if places_tp:
        modules["lmcache.v1.distributed.api"].get_kv_worker_ids = get_kv_worker_ids
    lmc_backend._salted_transfer_spec.cache_clear()
    assert lmc_backend._server_places_tp() is places_tp
    yield _InRepoHarness(places_tp=places_tp)
    lmc_backend._salted_transfer_spec.cache_clear()


@pytest.mark.parametrize("check", checks.ALL_CHECKS, ids=lambda c: c.__name__)
def test_in_repo_backend_conforms(harness, check):
    check(harness)


def test_run_conformance_runs_every_check(harness):
    conformance.run_conformance(harness)


def test_registration_passes_factors_only_to_an_lmcache_that_places_tp(harness):
    transfer = harness.make_transfer(world_size=4, tp_replicas=4)
    transfer.register(conformance.page_layout(tp_replicas=4))
    _, infos = harness.workers[-1].registered
    placed = [getattr(info, "tp_replicas", None) for info in infos]
    assert placed == ([4] * len(infos) if harness.places_tp else [None] * len(infos))


def test_kit_imports_only_the_protocol():
    """Vendorable: the kit's modules import nothing from ATOM but `mp.api`,
    and that only relatively."""
    import ast
    from pathlib import Path

    root = Path(conformance.__file__).parent
    for path in root.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                if node.level == 0:
                    assert not (node.module or "").startswith("atom"), path
                elif node.level == 2:
                    assert node.module is None, path
                    assert [a.name for a in node.names] == ["api"], path
            elif isinstance(node, ast.Import):
                assert all(not a.name.startswith("atom") for a in node.names), path


def test_the_kit_catches_a_transport_failure_reported_as_a_refusal(harness):
    """A backend that calls a maybe-sent submission "refused" would let ATOM
    free blocks the server may still write: the kit fails it."""
    make = harness.make_transfer

    class Overclaiming(lmc_backend.LMCacheTransferBackend):
        def submit_save(self, *args, **kwargs):
            try:
                return super().submit_save(*args, **kwargs)
            except ConnectionError as exc:
                raise api.SubmissionRefused(str(exc)) from exc

    def make_overclaiming(**kwargs):
        backend = make(**kwargs)
        backend.__class__ = Overclaiming
        return backend

    harness.make_transfer = make_overclaiming
    with pytest.raises(AssertionError, match="not a refusal"):
        checks.check_transfer_refusal(harness)


def test_the_kit_catches_a_handle_releasable_before_it_is_terminal(
    harness, monkeypatch
):
    monkeypatch.setattr(lmc_backend._LMCacheHandle, "releasable", lambda self: True)
    with pytest.raises(AssertionError, match="not terminal is not releasable"):
        checks.check_transfer_lifecycle(harness)


def test_the_kit_catches_a_close_that_does_not_drain(harness):
    make = harness.make_transfer

    def make_undrained(**kwargs):
        backend = make(**kwargs)
        harness.workers[-1].shutdown = lambda: None
        return backend

    harness.make_transfer = make_undrained
    with pytest.raises(AssertionError, match="terminal after it"):
        checks.check_close_drains(harness)


def test_the_kit_catches_a_bad_hash_chain_reported_as_a_refusal(harness, monkeypatch):
    """A request that breaks the protocol is the caller's bug, not something
    the backend could not serve."""
    monkeypatch.setattr(api.TransferRequest, "validate", lambda self, chunk: None)
    with pytest.raises(AssertionError, match="raised CallRefused"):
        checks.check_request_validation(harness)


def test_the_kit_catches_page_block_ids_derived_from_the_list(harness, monkeypatch):
    """A backend that sizes the expansion from whatever PAGE list it got."""

    def derive(self, pages, units, num_chunks, *, blocks_per_chunk):
        return [list(pages)] + [[-1] * (num_chunks - 1) + [u] for u in units]

    monkeypatch.setattr(api.NativeStateSpec, "expand_block_ids", derive)
    with pytest.raises(AssertionError, match=r"num_chunks \* blocks_per_chunk"):
        checks.check_native_block_ids(harness)


def test_a_native_backend_derives_blocks_per_chunk_from_the_layout(harness):
    layout = conformance.native_layout(chunk_tokens=CHUNK, block_size=4)
    transfer = harness.make_transfer(native_state=layout.native_state)
    transfer.register(layout)
    handle = transfer.submit_save(
        "s",
        conformance.transfer_request(start=0, end=CHUNK, state_units=(5, 6, 7)),
        object(),
    )
    assert harness.sent_block_ids(handle) == [[0, 1, 2, 3], [5], [6], [7]]
    with pytest.raises(ValueError, match="not aligned"):
        transfer.submit_save(
            "s",
            conformance.transfer_request(start=0, end=CHUNK + 4, state_units=(5, 6, 7)),
            object(),
        )
    transfer.close()


def test_a_native_layout_whose_chunk_is_not_whole_page_blocks_is_refused(harness):
    layout = conformance.native_layout(chunk_tokens=CHUNK, block_size=6)
    transfer = harness.make_transfer(native_state=layout.native_state)
    with pytest.raises(ValueError, match="whole number"):
        transfer.register(layout)
    assert harness.workers[-1].registered is None
    transfer.close()
