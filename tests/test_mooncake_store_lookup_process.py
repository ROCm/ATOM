# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_STORE_LOOKUP_PROCESS: the scheduler's Store lookups in a helper process
(`mooncake_store/lookup_process.py`), against the in-process lookup."""

import array
import functools
import logging
import os
import signal
from types import SimpleNamespace

import pytest
from kv_store_test_support import engine_config, install_fake_aiter
from wait_helpers import wait_until

from atom.kv_transfer.offload.kv_store.keys import chunk_hash_chain
from atom.kv_transfer.offload.mooncake_store.async_lookup import AsyncStoreLookup
from atom.kv_transfer.offload.mooncake_store.config import parse_mooncake_store_config
from atom.kv_transfer.offload.mooncake_store.keys import STORE_TAINT_KEY
from atom.kv_transfer.offload.mooncake_store.lookup_process import ProcessStoreLookup
from atom.kv_transfer.offload.mooncake_store.scheduler import (
    MooncakeStoreOffloadScheduler,
    _StoreLookup,
)
from atom.kv_transfer.offload.mooncake_store.state_tier import StoreImageProbe

CHUNK, WORLD, NAMESPACE = 8, 2, "process-test"
PROMPT = 48
EXTRA = {
    "mooncake_store.master": "10.0.0.1:26051",
    "mooncake_store.metadata": "http://10.0.0.1:26080/metadata",
    "mooncake_store.local_hostname": "10.0.0.2",
    "mooncake_store.protocol": "tcp",
    "mooncake_store.chunk_tokens": CHUNK,
}


class _Client:
    """A Store that holds `held`."""

    def __init__(self, held):
        self.held = held

    def exists(self, keys):
        return [int(key in self.held) for key in keys]


class _Backend(_StoreLookup):
    """`_StoreLookup` over `_Client`; rebuilt in the helper from its arguments."""

    def __init__(self, *args, held, **kwargs):
        super().__init__(*args, **kwargs)
        self.held = set(held)

    def _connect(self, pool):
        pool.client = _Client(self.held)
        return True


class _BrokenBackend(_Backend):
    def lookup(self, seq, lookup_id=None):
        raise ValueError("a bug in the lookup")


KWARGS = {"namespace": NAMESPACE, "world": WORLD, "chunk_tokens": CHUNK}


def _cfg():
    return parse_mooncake_store_config({"kv_connector_extra_config": EXTRA})


def _seq():
    return SimpleNamespace(
        id=1,
        token_ids=array.array("i", range(PROMPT)),
        num_tokens=PROMPT,
        num_prompt_tokens=PROMPT,
        cache_seed=-1,
    )


def _held(second_rank_chunks=3):
    """Every chunk of rank 0, the first few of rank 1."""
    local = _StoreLookup(_cfg(), **KWARGS)
    hashes = chunk_hash_chain(_seq().token_ids, CHUNK)
    keys = local._rank_keys(hashes, 0, PROMPT // CHUNK)
    return keys[: PROMPT // CHUNK + second_rank_chunks]


@pytest.fixture
def lookups():
    """Builds a helper-process lookup and the in-process one it must match."""
    built = []

    def build(held, backend=_Backend):
        remote = ProcessStoreLookup(
            _cfg(), backend=functools.partial(backend, held=held), **KWARGS
        )
        built.append(remote)
        assert remote._conn.poll(60)  # it is up
        # What it falls back to asks the same Store.
        remote._connect = lambda pool: _Backend._connect(
            SimpleNamespace(held=set(held)), pool
        )
        return remote, _Backend(_cfg(), held=held, **KWARGS)

    yield build
    for remote in built:
        remote.close()
        remote.proc.join(10)
        assert not remote.proc.is_alive()


def test_the_helper_answers_as_the_in_process_lookup(lookups):
    probe = StoreImageProbe(NAMESPACE, WORLD, [0, 1], "layout", 4, CHUNK)
    images, image_keys = probe.keys(_seq())
    remote, local = lookups([*_held(), *image_keys[:WORLD]])
    remote.image_probe = local.image_probe = probe
    a, b = _seq(), _seq()

    assert remote.lookup(a, "1") == local.lookup(b, "1") == 3 * CHUNK
    assert a._kv_store_chunk_hashes == b._kv_store_chunk_hashes
    assert remote.take_found_images("1") == local.take_found_images("1") == images[:1]
    # Asked again, with the hashes known: the probe needs the tokens still.
    assert remote.lookup(a, "1") == 3 * CHUNK
    assert remote.take_found_images("1") == images[:1]
    assert remote._pools[0].client is None
    # The next lookup has the hashes, and no probe asks for the tokens.
    remote.image_probe = None
    a.token_ids = None
    assert remote.lookup(a, "1") == 3 * CHUNK

    assert remote.renew(a, CHUNK, PROMPT) == local.renew(b, CHUNK, PROMPT) == 5 + 2
    renewed = remote.renew_keys(remote.renew_key_snapshot(a, 0, PROMPT))
    assert renewed == local.renew_keys(local.renew_key_snapshot(b, 0, PROMPT)) == 9
    # All of it in the helper: this side opened no client.
    assert remote.proc.pid != os.getpid()
    assert remote._pools[0].client is None


def test_a_retired_image_is_not_asked_for_in_the_helper(lookups):
    probe = StoreImageProbe(NAMESPACE, WORLD, [0, 1], "layout", 4, CHUNK)
    images, image_keys = probe.keys(_seq())
    remote, _ = lookups([*_held(), *image_keys])
    remote.image_probe = probe
    remote.lookup(_seq(), "1")
    assert remote.take_found_images("1") == images
    probe.skip = {images[0]: None}
    remote.lookup(_seq(), "2")
    assert remote.take_found_images("2") == images[1:]
    # A later lookup of a request replaces what its last one found.
    remote.lookup(_seq(), "3")
    probe.skip = dict.fromkeys(images)
    remote.lookup(_seq(), "3")
    assert remote.take_found_images("3") == []


def test_a_lost_helper_leaves_the_lookups_in_this_process(lookups, caplog):
    remote, _ = lookups(_held())
    assert remote.lookup(_seq(), "1") == 3 * CHUNK
    os.kill(remote.proc.pid, signal.SIGKILL)
    remote.proc.join(10)
    with caplog.at_level(logging.ERROR, logger="atom"):
        assert remote.lookup(_seq(), "2") == 3 * CHUNK
        assert remote.renew(_seq(), 0, CHUNK) == WORLD
    [error] = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert "is gone" in error.getMessage()
    assert remote._pools[0].client is not None


def test_a_tainted_store_stays_tainted_when_the_helper_is_lost(lookups):
    remote, _ = lookups([*_held(), STORE_TAINT_KEY])
    assert remote.lookup(_seq(), "1") == 0
    os.kill(remote.proc.pid, signal.SIGKILL)
    remote.proc.join(10)
    remote._connect = lambda pool: pytest.fail("a tainted Store is asked again")
    assert remote.lookup(_seq(), "2") == 0


def test_a_store_this_process_saw_tainted_is_tainted_in_the_helper(
    monkeypatch, lookups
):
    """The marker found while the helper starts, and gone before it asks."""
    remote, _ = lookups(_held())
    with monkeypatch.context() as starting:
        starting.setattr(remote._conn.__class__, "poll", lambda *_: False)
        starting.setattr(
            remote,
            "_connect",
            lambda pool: _Backend._connect(
                SimpleNamespace(held={*_held(), STORE_TAINT_KEY}), pool
            ),
        )
        assert remote.lookup(_seq(), "1") == 0
    remote._pools[0].client = None
    assert remote.lookup(_seq(), "2") == 0
    assert remote._pools[0].client is None  # the helper said so


def test_a_lookup_that_raises_in_the_helper_is_asked_again_here(lookups):
    remote, _ = lookups(_held(), backend=_BrokenBackend)
    assert remote.lookup(_seq(), "1") == 3 * CHUNK
    assert remote._pools[0].client is not None
    # The helper goes on: a renewal is still its.
    remote._pools[0].client = None
    assert remote.renew(_seq(), 0, CHUNK) == WORLD
    assert remote._pools[0].client is None


def test_a_helper_that_is_not_up_yet_holds_up_no_lookup(monkeypatch, lookups):
    remote, _ = lookups(_held())
    with monkeypatch.context() as starting:
        starting.setattr(remote._conn.__class__, "poll", lambda *_: False)
        assert remote.lookup(_seq(), "1") == 3 * CHUNK
        assert remote._pools[0].client is not None
    remote._pools[0].client = None
    assert remote.lookup(_seq(), "2") == 3 * CHUNK
    assert remote._pools[0].client is None


def test_close_ends_a_lookup_that_waits_and_the_helper(lookups):
    remote, _ = lookups(_held())
    os.kill(remote.proc.pid, signal.SIGSTOP)  # a helper that never answers
    client = AsyncStoreLookup(remote)
    assert client.submit(_seq(), "1")
    [waiting] = client.pending.values()
    wait_until(waiting.running, "the lookup under way")
    client.close()
    remote.close()
    with pytest.raises(RuntimeError, match="closed"):
        waiting.result(timeout=10)


# -- the switch ----------------------------------------------------------------


@pytest.fixture
def aiter(monkeypatch):
    install_fake_aiter(monkeypatch)


class _Named(ProcessStoreLookup):
    """The class the scheduler picks, without starting its process."""

    def __init__(self, *args, **kwargs):
        _StoreLookup.__init__(self, *args, **kwargs)

    def close(self): ...


@pytest.mark.parametrize(
    "switch, pp_rank, role, runs",
    [
        (None, 0, "kv_both", False),
        ("0", 0, "kv_both", False),
        ("1", 0, "kv_both", True),
        ("1", 0, "kv_consumer", True),
        ("1", 0, "kv_producer", False),  # saves only
        ("1", 1, "kv_both", False),
    ],
)
def test_the_switch_starts_a_helper_where_lookups_run(
    monkeypatch, aiter, switch, pp_rank, role, runs
):
    from atom.kv_transfer.offload.mooncake_store import lookup_process

    monkeypatch.setattr(lookup_process, "ProcessStoreLookup", _Named)
    if switch is None:
        monkeypatch.delenv("ATOM_STORE_LOOKUP_PROCESS", raising=False)
    else:
        monkeypatch.setenv("ATOM_STORE_LOOKUP_PROCESS", switch)
    config = engine_config("mooncake_store", EXTRA, pp=2)
    config.parallel_config.pipeline_parallel_rank = pp_rank
    config.kv_transfer_config["kv_role"] = role
    scheduler = MooncakeStoreOffloadScheduler(config)
    try:
        assert isinstance(scheduler._lookup_client.backend, _Named) is runs
    finally:
        scheduler.close()


def test_a_scheduler_whose_lookups_read_its_own_index_keeps_them(
    monkeypatch, aiter, caplog
):
    monkeypatch.setenv("ATOM_STORE_LOOKUP_PROCESS", "1")
    monkeypatch.setattr(MooncakeStoreOffloadScheduler, "supports_lookup_process", False)
    with caplog.at_level(logging.WARNING, logger="atom"):
        scheduler = MooncakeStoreOffloadScheduler(
            engine_config("mooncake_store", EXTRA)
        )
    try:
        assert type(scheduler._lookup_client.backend) is _StoreLookup
        assert "ATOM_STORE_LOOKUP_PROCESS is off" in caplog.text
    finally:
        scheduler.close()
