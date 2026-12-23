# SPDX-License-Identifier: MIT
"""Exercise asynchronous retirement against a real Store lookup helper."""

from __future__ import annotations

import functools
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_mooncake_store_lookup_process as process_tests

from atom.kv_transfer.offload.mooncake_store import async_lookup
from atom.kv_transfer.offload.mooncake_store.lookup_process import RemoteStoreLookup
from atom.kv_transfer.offload.mooncake_store.scheduler import (
    MooncakeStoreOffloadScheduler,
)


class PausedBackend(process_tests.FakeBackend):
    def __init__(self, cfg, *, directory, block_mode, **kwargs):
        self.directory = Path(directory)
        self.block_mode = block_mode
        self.paused_once = False
        super().__init__(cfg, **kwargs)

    def _pause_once(self):
        if self.paused_once:
            return
        self.paused_once = True
        (self.directory / "entered").touch()
        deadline = time.monotonic() + 10
        while not (self.directory / "release").exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("test did not release the helper")
            time.sleep(0.005)

    def lookup(self, seq, lookup_id=None):
        if self.block_mode == "lookup" and lookup_id == "reuse":
            self._pause_once()
        return super().lookup(seq, lookup_id)

    def renew_key_codes(self, keys):
        if self.block_mode == "keep":
            self._pause_once()
        return super().renew_key_codes(keys)


def wait_for(predicate, timeout=10):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("asynchronous condition did not become true")
        time.sleep(0.001)


@pytest.fixture
def client_factory(tmp_path):
    clients = []

    def make(mode):
        directory = tmp_path / str(len(clients))
        directory.mkdir()
        held = process_tests.held()
        held[process_tests.A].append("image-19")
        remote = RemoteStoreLookup(
            process_tests.config(),
            namespace=process_tests.NS,
            world=process_tests.WORLD,
            chunk_tokens=process_tests.CHUNK,
            backend=functools.partial(
                PausedBackend, held=held, directory=str(directory), block_mode=mode
            ),
        )
        remote.image_probe = process_tests.ImageProbe()
        # Spawn and import before testing the controlled in-flight call.
        remote.lookup(process_tests.sequence("warm"), "warm")
        client = async_lookup.AsyncStoreLookup(remote)
        clients.append((client, directory))
        return client, directory

    yield make
    for client, directory in clients:
        (directory / "release").touch()
        client.close()


def test_cleared_lookup_does_not_publish_late_state_images(client_factory):
    client, directory = client_factory("lookup")
    request = process_tests.sequence("reuse")
    assert client.submit(request, "reuse")
    old_future = client.pending["reuse"]
    wait_for(lambda: (directory / "entered").exists())
    client.clear_lookup_status("reuse")
    (directory / "release").touch()
    wait_for(old_future.done)
    assert client.backend.take_found_images("reuse") == []
    assert getattr(request, "_store_found_images", ()) == ()
    assert client.peek("reuse", seq=request) is None


@pytest.mark.parametrize("same_object", [False, True])
def test_reused_sid_cannot_observe_old_helper_snapshot(
    client_factory, monkeypatch, same_object
):
    client, directory = client_factory("lookup")
    first_answer, continue_queries = threading.Event(), threading.Event()

    def answered():
        if not first_answer.is_set():
            first_answer.set()
            assert continue_queries.wait(10)

    monkeypatch.setattr(async_lookup, "on_answer", answered)
    original = process_tests.sequence("reuse")
    replacement = original if same_object else process_tests.sequence("reuse")
    assert client.submit(original, "reuse")
    old_future = client.pending["reuse"]
    wait_for(lambda: (directory / "entered").exists())
    client.clear_lookup_status("reuse")
    assert client.submit(replacement, "reuse")
    new_future = client.pending["reuse"]
    try:
        (directory / "release").touch()
        assert first_answer.wait(10)
        assert old_future.done() and not new_future.done()
        assert client.peek("reuse", seq=replacement) is None
        assert client.backend.take_found_images("reuse") == []
        assert getattr(replacement, "_store_found_images", ()) == ()
        assert not hasattr(replacement, "_kv_store_chunk_hashes")
    finally:
        continue_queries.set()
    wait_for(new_future.done)
    assert client.lookup(replacement, "reuse") == 48
    assert client.take_found_images("reuse", replacement) == (19,)
    assert client.found_images("reuse", replacement) == (19,)
    assert replacement._store_found_images == (19,)


def test_retired_remote_keeper_result_cannot_replace_new_request(client_factory):
    client, directory = client_factory("keep")
    client.start_keeper()
    original = process_tests.sequence("reuse")
    replacement = process_tests.sequence("reuse")
    assert client.keep_submit([("reuse", original, 6, (19,))]) == 1
    wait_for(lambda: (directory / "entered").exists())
    client.keep_forget("reuse")
    (directory / "release").touch()
    wait_for(lambda: not client.keep_outstanding("reuse"))
    assert client.keep_take() == {}
    assert client.keep_submit([("reuse", replacement, 6, (19,))]) == 1
    wait_for(lambda: not client.keep_outstanding("reuse"))
    answer = client.keep_take()["reuse"]
    assert answer.seq is replacement
    assert client.backend.kept_held_end(answer, 0, 48, (19,)) == 48
    assert all(pool.client is None for pool in client.backend._pools)


def test_keeper_ignores_live_seq_snapshot_before_ticket_validation(
    client_factory, monkeypatch
):
    client, directory = client_factory("lookup")
    ready, validate = threading.Event(), threading.Event()
    original_lookup = client.backend.lookup

    def before_validation(request, lookup_id=None):
        answer = original_lookup(request, lookup_id)
        if not ready.is_set():
            ready.set()
            assert validate.wait(10)
        return answer

    monkeypatch.setattr(client.backend, "lookup", before_validation)
    request = process_tests.sequence("reuse")
    assert client.submit(request, "reuse")
    old_future = client.pending["reuse"]
    wait_for(lambda: (directory / "entered").exists())
    client.clear_lookup_status("reuse")
    assert client.submit(request, "reuse")
    current_future = client.pending["reuse"]
    (directory / "release").touch()
    try:
        assert ready.wait(10)
        # The backend has written the live sequence, but Async has not yet
        # checked the retired ticket. Neither consumer may use that field.
        assert request._store_found_images == (19,)
        assert client.found_images("reuse", request) == ()
        assert client.take_found_images("reuse", request) == ()
        holder = SimpleNamespace(_lookup_client=client, chunk_size=process_tests.CHUNK)
        item = MooncakeStoreOffloadScheduler._keep_item(holder, request, "reuse", 48)
        assert item[3] == ()
    finally:
        validate.set()
    wait_for(old_future.done)
    wait_for(current_future.done)
    assert client.lookup(request, "reuse") == 48
    assert client.found_images("reuse", request) == (19,)
