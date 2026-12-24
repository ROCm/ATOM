# SPDX-License-Identifier: MIT
"""CPU process tests for the current Store lookup contract."""

from __future__ import annotations

import array
import dataclasses
import functools
import os
import threading
import time
from types import SimpleNamespace

import pytest

from atom.kv_transfer.offload.kv_store import keys as store_keys
from atom.kv_transfer.offload.mooncake_store import lookup_process
from atom.kv_transfer.offload.mooncake_store.config import parse_mooncake_store_config
from atom.kv_transfer.offload.mooncake_store.keys import STORE_TAINT_KEY
from atom.kv_transfer.offload.mooncake_store.lookup_process import (
    RemoteStoreLookup,
    StoreLookupProcessError,
)
from atom.kv_transfer.offload.mooncake_store.scheduler import _StoreLookup

A, B = "127.0.0.1:26051", "127.0.0.1:26151"
CHUNK, WORLD, NS = 8, 2, "process-test"


class FakeClient:
    def __init__(self, held):
        self.held = set(held)

    def exists(self, keys):
        return [int(key in self.held) for key in keys]


class FakeBackend(_StoreLookup):
    def __init__(self, cfg, *, held, actions=None, **kwargs):
        if actions == "refuse":
            raise ValueError("backend refused construction")
        self.held = held
        self.actions = actions or {}
        super().__init__(cfg, **kwargs)

    def _connect(self, pool):
        pool.client = FakeClient(self.held.get(pool.pool.master, ()))
        return True

    def lookup(self, seq, lookup_id=None):
        action = self.actions.get(lookup_id)
        if action == "exit":
            os._exit(3)
        if action == "sleep":
            time.sleep(60)
        if action == "raise":
            raise ValueError("lookup failed in helper")
        if action == "unanswered":
            return None
        return super().lookup(seq, lookup_id)


class ImageProbe:
    def keys(self, seq):
        assert seq.token_ids is not None
        return [19], ["image-19"]

    def present(self, images, codes):
        return list(images) if codes == [1] else []

    def image_keys(self, image):
        return [f"image-{image}"]


def config(pools=1):
    extra = {
        "mooncake_store.local_hostname": "127.0.0.1",
        "mooncake_store.chunk_tokens": CHUNK,
    }
    if pools == 1:
        extra.update(
            {
                "mooncake_store.master": A,
                "mooncake_store.metadata": "http://127.0.0.1:26080/metadata",
                "mooncake_store.protocol": "tcp",
            }
        )
    else:
        extra["mooncake_store.pools"] = {
            "rdma0": {"master": A, "metadata": "http://127.0.0.1:26080/metadata"},
            "rdma1": {"master": B, "metadata": "http://127.0.0.1:26080/metadata"},
        }
    return parse_mooncake_store_config({"kv_connector_extra_config": extra})


def sequence(sid="seq", n=48):
    return SimpleNamespace(
        id=sid,
        token_ids=array.array("i", range(n)),
        num_prompt_tokens=n,
        num_tokens=n,
        cache_seed=None,
        prompt_hash_chain=None,
    )


def keys(rank, chunks):
    hashes = store_keys.chunk_hash_chain(list(range(48)), CHUNK)
    return [store_keys.chunk_keys(NS, rank, WORLD, hashes, i, i + 1)[0] for i in chunks]


def held(ranked=6, pools=1):
    first, second = keys(0, range(6)), keys(1, range(ranked))
    return {A: first + second} if pools == 1 else {A: first, B: second}


@pytest.fixture
def pair():
    created = []

    def build(ranked=6, pools=1, extra=None, actions=None):
        data = held(ranked, pools)
        if extra:
            data[A] += list(extra)
        cfg = config(pools)
        kwargs = {"namespace": NS, "world": WORLD, "chunk_tokens": CHUNK}
        factory = functools.partial(FakeBackend, held=data, actions=actions)
        remote = RemoteStoreLookup(cfg, backend=factory, **kwargs)
        local = factory(cfg, **kwargs)
        created.append((remote, local))
        return remote, local

    yield build
    for remote, local in created:
        remote.close()
        local.close()


@pytest.mark.parametrize("ranked", [0, 3, 6])
@pytest.mark.parametrize("pools", [1, 2])
def test_remote_lookup_matches_current_backend(pair, ranked, pools):
    remote, local = pair(ranked, pools)
    for sid in ("one", "two"):
        a, b = sequence(sid), sequence(sid)
        assert remote.lookup(a, sid) == local.lookup(b, sid) == ranked * CHUNK
        assert a._kv_store_chunk_hashes == b._kv_store_chunk_hashes
        for name in ("lookups", "uneven_lookups", "stranded_objects"):
            assert getattr(remote, name) == getattr(local, name)
    assert remote._proc.pid != os.getpid()
    assert all(pool.client is None and pool.executor is None for pool in remote._pools)


@pytest.mark.parametrize("pools", [1, 2])
def test_renew_keeps_integer_api_and_codes_are_separate(pair, pools):
    remote, local = pair(3, pools)
    a, b = sequence(), sequence()
    assert remote.renew(a, 8, 48) == local.renew(b, 8, 48) == 7
    selected = tuple(keys(1, range(6)))
    assert remote.renew_keys(selected) == local.renew_keys(selected) == 3
    assert isinstance(remote.renew_keys(selected), int)
    assert remote.renew_key_codes(selected) == tuple(local.renew_key_codes(selected))
    assert remote.renew_keys(()) == 0
    assert remote.renew_key_codes(()) == ()


def test_cached_prompt_is_not_sent_again(pair):
    remote, _ = pair()
    seq = sequence()
    remote.lookup(seq, "first")
    snapshot = lookup_process._prompt(seq, False, CHUNK)
    assert snapshot.token_ids is None
    assert snapshot._kv_store_chunk_hashes == seq._kv_store_chunk_hashes
    seq._kv_store_chunk_hashes = b"stale"
    snapshot = lookup_process._prompt(seq, False, CHUNK)
    assert snapshot.token_ids == seq.token_ids
    assert snapshot._kv_store_chunk_hashes is None


def test_state_images_are_parent_snapshots_and_taken_once(pair):
    remote, local = pair(extra=["image-19"])
    remote.image_probe = local.image_probe = ImageProbe()
    a, b = sequence(), sequence()
    assert remote.lookup(a, "image") == local.lookup(b, "image")
    assert remote.take_found_images("image") == local.take_found_images("image") == [19]
    assert remote.take_found_images("image") == []
    assert a._store_found_images == (19,)
    assert lookup_process._prompt(a, True, CHUNK).token_ids is not None


def test_parent_keeper_preserves_sequence_identity(pair):
    remote, local = pair(3, 2)
    a, b = sequence(), sequence()
    remote.lookup(a, "a")
    local.lookup(b, "b")
    got, count = remote.keep([("one", a, 6, ())])
    expected, expected_count = local.keep([("one", b, 6, ())])
    assert count == expected_count
    assert got["one"].seq is a
    assert dataclasses.replace(got["one"], seq=None, sent_at=0) == dataclasses.replace(
        expected["one"], seq=None, sent_at=0
    )
    assert all(pool.client is None for pool in remote._pools)


def test_tainted_snapshot_is_local_and_survives_restart(pair):
    remote, _ = pair(extra=[STORE_TAINT_KEY])
    assert remote.lookup(sequence(), "one") == 0
    assert remote.tainted_pools() == frozenset({0})
    remote._proc.kill()
    remote._proc.wait()
    with pytest.raises(StoreLookupProcessError):
        remote.lookup(sequence(), "failed")
    remote._start_after = 0
    assert remote.lookup(sequence(), "again") == 0
    assert remote.tainted_pools() == frozenset({0})


def test_backend_exception_leaves_helper_usable(pair):
    remote, _ = pair(actions={"bad": "raise"})
    with pytest.raises(RuntimeError, match="lookup failed in helper"):
        remote.lookup(sequence(), "bad")
    pid = remote._proc.pid
    assert remote.lookup(sequence(), "good") == 48
    assert remote._proc.pid == pid


def test_helper_loss_answers_error_then_restarts_without_resetting_totals(pair):
    remote, _ = pair(actions={"lost": "exit"})
    assert remote.lookup(sequence(), "first") == 48
    assert remote.lookups == 1
    with pytest.raises(StoreLookupProcessError):
        remote.lookup(sequence(), "lost")
    with pytest.raises(StoreLookupProcessError, match="not running"):
        remote.lookup(sequence(), "cooldown")
    remote._start_after = 0
    assert remote.lookup(sequence(), "restart") == 48
    assert remote.lookups == 2


def test_unanswered_lookup_has_no_stale_image_snapshot(pair):
    remote, _ = pair(extra=["image-19"], actions={"none": "unanswered"})
    remote.image_probe = ImageProbe()
    seq = sequence()
    assert remote.lookup(seq, "good") == 48
    assert seq._store_found_images == (19,)
    assert remote.lookup(seq, "none") is None
    assert seq._store_found_images == ()
    assert remote.take_found_images("none") == []


def test_failed_start_is_clean_and_rate_limited(pair):
    remote, _ = pair()
    remote._backend = functools.partial(FakeBackend, held=held(), actions="refuse")
    with pytest.raises(StoreLookupProcessError, match="did not start"):
        remote.lookup(sequence(), "start")
    assert remote._proc is remote._conn is None
    with pytest.raises(StoreLookupProcessError, match="not running"):
        remote.lookup(sequence(), "cooldown")


def test_close_interrupts_a_waiting_call_and_prevents_new_helpers(pair):
    remote, _ = pair(actions={"blocked": "sleep"})
    remote.lookup(sequence(), "warm")
    proc = remote._proc
    entered = threading.Event()
    failures = []

    def run():
        entered.set()
        try:
            remote.lookup(sequence(), "blocked")
        except StoreLookupProcessError as exc:
            failures.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    assert entered.wait(5)
    deadline = time.monotonic() + 5
    while not remote._lock.locked() and time.monotonic() < deadline:
        time.sleep(0.001)
    remote.close()
    thread.join(5)
    assert not thread.is_alive()
    assert failures and isinstance(failures[0], StoreLookupProcessError)
    assert proc.poll() is not None
    with pytest.raises(StoreLookupProcessError, match="closed"):
        remote.lookup(sequence(), "after")


@pytest.mark.parametrize("action", ["raise", "exit"])
def test_failed_lookup_clears_previous_lifecycle_images(pair, action):
    remote, _ = pair(extra=["image-19"], actions={"bad": action})
    remote.image_probe = ImageProbe()
    seq = sequence()
    assert remote.lookup(seq, "good") == 48
    assert seq._store_found_images == (19,)
    remote._found_images["bad"] = [19]
    with pytest.raises(RuntimeError):
        remote.lookup(seq, "bad")
    assert seq._store_found_images == ()
    assert remote.take_found_images("bad") == []


def test_lost_helper_renewal_preserves_integer_contract(pair):
    remote, _ = pair()
    remote.close()
    assert remote.renew(sequence(), 0, 48) == 0
    assert isinstance(remote.renew(sequence(), 0, 48), int)


def test_malformed_state_does_not_partially_add_counters(pair):
    remote, _ = pair()
    counters = dict.fromkeys(lookup_process._STATS, 0)
    counters["lookups"] = 1
    counters["renew_images_lost"] = -1
    with pytest.raises(ValueError, match="counters decreased"):
        remote._mirror(((0,), (123.0,), counters))
    assert remote.lookups == 0
    assert not remote.tainted_pools()
    assert remote._pools[0].paused_until == 0


def test_popen_failure_closes_inherited_socket_descriptors(pair, monkeypatch):
    remote, _ = pair()
    before = set(os.listdir("/proc/self/fd"))

    def fail(*args, **kwargs):
        raise OSError("test Popen failure")

    monkeypatch.setattr(lookup_process.subprocess, "Popen", fail)
    with pytest.raises(StoreLookupProcessError, match="test Popen failure"):
        remote.lookup(sequence(), "failed-start")
    assert remote._proc is remote._conn is None
    assert set(os.listdir("/proc/self/fd")) == before


def test_close_during_startup_reaps_the_child(pair, monkeypatch):
    remote, _ = pair()
    ready = threading.Event()
    resume = threading.Event()
    processes = []
    failures = []
    original = lookup_process.subprocess.Popen

    def pause(*args, **kwargs):
        proc = original(*args, **kwargs)
        processes.append(proc)
        ready.set()
        assert resume.wait(5)
        return proc

    monkeypatch.setattr(lookup_process.subprocess, "Popen", pause)

    def run():
        try:
            remote.lookup(sequence(), "starting")
        except StoreLookupProcessError as exc:
            failures.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    assert ready.wait(5)
    remote.close()
    resume.set()
    thread.join(5)
    assert not thread.is_alive()
    assert failures and isinstance(failures[0], StoreLookupProcessError)
    assert remote._proc is remote._conn is None
    assert processes[0].poll() is not None
