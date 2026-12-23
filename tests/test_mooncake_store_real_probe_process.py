# SPDX-License-Identifier: MIT
"""Real Store image probes and parsed configs crossing the lookup helper."""

from __future__ import annotations

import array
import copy
import functools
import os
import time
from collections import deque

import pytest
import test_mooncake_store_lookup_process as process_tests
import test_mooncake_store_offload as offload
import test_mooncake_store_state_tier as state_tests

from atom.kv_transfer.offload.metadata import LoadSpec
from atom.kv_transfer.offload.mooncake_store import lookup_process
from atom.kv_transfer.offload.mooncake_store.config import MooncakeStoreOffloadConfig
from atom.kv_transfer.offload.mooncake_store.scheduler import _StoreLookup
from atom.kv_transfer.offload.mooncake_store.state_tier import (
    MooncakeStoreStateScheduler,
    StoreImageProbe,
)
from atom.model_engine.prefix_hash import (
    ShippedChain,
    chained_block_hashes,
    prompt_fingerprint,
)
from atom.model_engine.sequence import SequenceStatus
from atom.utils import envs

aiter_arch = offload.aiter_arch


class RealProbeBackend(process_tests.FakeBackend):
    """Only native RPCs are faked. IPC payload classes are the product's."""

    def __init__(self, cfg, *, all_flags=False, **kwargs):
        assert isinstance(cfg, MooncakeStoreOffloadConfig)
        if all_flags:
            assert envs.ATOM_STORE_LOOKUP_PROCESS
            assert envs.ATOM_STORE_LEASE_KEEPER
            assert envs.ATOM_STORE_KEEP_REACH
        super().__init__(cfg, **kwargs)

    def lookup(self, seq, lookup_id=None):
        assert isinstance(self.image_probe, StoreImageProbe)
        assert isinstance(seq.token_ids, array.array)
        assert seq.token_ids.typecode == "i"
        assert isinstance(seq.prompt_hash_chain, ShippedChain)
        assert isinstance(seq.prompt_hash_chain.hashes, array.array)
        assert seq.prompt_hash_chain.hashes.typecode == "Q"
        assert seq.prompt_hash_chain.cache_seed == seq.cache_seed
        assert seq.prompt_hash_chain.fingerprint == prompt_fingerprint(seq)
        return super().lookup(seq, lookup_id)


def request(sid, *, seed=-1, n=48):
    seq = offload._seq(
        sid, n, num_tokens=n, cache_seed=seed, status=SequenceStatus.WAITING
    )
    hashes = chained_block_hashes(
        seq.token_ids, offload.BLOCK, 0, n // offload.BLOCK, seed
    )
    seq.prompt_hash_chain = ShippedChain(
        offload.BLOCK, seed, n, prompt_fingerprint(seq), array.array("Q", hashes)
    )
    return seq


def held_keys(backend, seq, probe, *, partial_image=False):
    hashes = offload.prompt_chunk_hashes(seq, offload.CHUNK)
    keys = backend._rank_keys(hashes, 0, len(hashes) // offload.keys.DIGEST_BYTES)
    images, image_keys = probe.keys(seq)
    if partial_image:
        # At least one holder of the middle image is missing.
        image_keys.remove(probe.image_keys(images[1])[-1])
        images = images[:1] + images[2:]
    return keys + image_keys, images


def wait_for(predicate, timeout=30):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("helper condition did not complete")
        time.sleep(0.002)


@pytest.mark.parametrize(
    "world,holders,layout,seed",
    [
        (1, (0,), "kda:test-layout", -1),
        (4, (2, 3), "kda:test-layout", 0xFEDCBA9876543210),
        (2, (0, 1), "draft-window:test-layout", 0x12345678),
    ],
)
def test_real_probe_config_tokens_and_salted_chain_cross_helper(
    world, holders, layout, seed
):
    cfg = process_tests.config()
    probe = StoreImageProbe(
        process_tests.NS, world, holders, layout, offload.BLOCK, offload.CHUNK
    )
    seq = request("real-probe", seed=seed)
    kwargs = {
        "namespace": process_tests.NS,
        "world": world,
        "chunk_tokens": offload.CHUNK,
    }
    local = _StoreLookup(cfg, **kwargs)
    data, expected_images = held_keys(local, seq, probe, partial_image=True)
    factory = functools.partial(RealProbeBackend, held={process_tests.A: data})
    local.close()
    local = factory(cfg, **kwargs)
    remote = lookup_process.RemoteStoreLookup(cfg, backend=factory, **kwargs)
    remote.image_probe = local.image_probe = probe
    try:
        plain = copy.deepcopy(seq)
        assert (
            remote.lookup(seq, "real-probe") == local.lookup(plain, "real-probe") == 48
        )
        assert (
            remote.take_found_images("real-probe")
            == local.take_found_images("real-probe")
            == expected_images
        )
        assert seq._kv_store_chunk_hashes == plain._kv_store_chunk_hashes
        # A cached KV digest still ships token arrays when images are probed.
        assert remote.lookup(seq, "again") == 48
        assert remote.take_found_images("again") == expected_images
        # The media-derived salt keeps both KV and state keys separate.
        salted = request(
            "different-media", seed=0x13579BDF if seed == -1 else seed ^ 0x13579BDF
        )
        assert remote.lookup(salted, "different-media") == 0
        assert remote.take_found_images("different-media") == []
        assert salted._kv_store_chunk_hashes != seq._kv_store_chunk_hashes
        # Replacing the actual probe updates its layout in the live helper.
        remote.image_probe = StoreImageProbe(
            process_tests.NS,
            world,
            holders,
            layout + "-other",
            offload.BLOCK,
            offload.CHUNK,
        )
        assert remote.lookup(seq, "different-layout") == 48
        assert remote.take_found_images("different-layout") == []
        assert remote._proc.pid != os.getpid()
        assert all(
            pool.client is None and pool.executor is None for pool in remote._pools
        )
    finally:
        remote.close()
        local.close()


@pytest.mark.parametrize("pp,tp,holders", [(1, 1, ()), (2, 2, (1,))])
def test_three_flags_real_state_scheduler_helper_keeper_and_release(
    monkeypatch, pp, tp, holders
):
    for name in (
        "ATOM_STORE_LOOKUP_PROCESS",
        "ATOM_STORE_LEASE_KEEPER",
        "ATOM_STORE_KEEP_REACH",
    ):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("ATOM_STORE_ASYNC_RENEW", "0")
    scheduler = MooncakeStoreStateScheduler(
        state_tests._k3_config(pp=pp, tp=tp, offload_min_load_tokens=0)
    )
    remote = scheduler._lookup_client.backend
    assert isinstance(remote, lookup_process.RemoteStoreLookup)
    index = state_tests._bind_state(scheduler, holders=holders)
    probe = remote.image_probe
    assert isinstance(probe, StoreImageProbe)
    seq = request(73, seed=0x12345678, n=40)
    data, images = held_keys(remote, seq, probe)
    remote._backend = functools.partial(
        RealProbeBackend, held={offload.MASTER: data}, all_flags=True
    )
    helper = None
    try:
        assert scheduler._lease_keeper and not scheduler._async_renew
        assert scheduler._lookup_client._keeper is not None
        assert callable(scheduler.keep_leases)
        scheduler.prefetch_lookups([seq])
        wait_for(lambda: scheduler._lookup_client.answered("73"))
        # Admission leaves the prompt's final block to compute, on the chunk grid.
        assert scheduler.get_num_new_matched_tokens(seq) == (32, True)
        assert all(index.could_serve(h) for h in images)
        assert scheduler._lookup_client.found_images("73", seq) == tuple(images)
        seq.offload_joint = offload.SimpleNamespace(load_hash=images[-1])
        scheduler._lookup_results["73"] = (seq, 32)
        scheduler._load_specs["73"] = LoadSpec(0, 32, False)
        scheduler._looked_up_at["73"] = time.monotonic() - 2
        scheduler.keep_leases(deque([seq]), 1)
        wait_for(lambda: not scheduler._lookup_client.keep_outstanding("73"))
        scheduler._harvest_kept_leases()
        kept = scheduler._kept_leases["73"]
        assert kept.seq is seq
        assert remote.kept_held_end(kept, 0, 32, (images[-1],)) == 32
        assert (
            scheduler._ensure_lookup_pin(seq, "73", scheduler._load_specs["73"]) is True
        )
        scheduler._release_lookup("73")
        assert "73" not in scheduler._kept_leases
        assert scheduler._lookup_client.found_images("73", seq) == ()
        assert all(pool.client is None for pool in remote._pools)
        helper = remote._proc
    finally:
        scheduler.close()
    assert helper is not None and helper.poll() is not None


def test_state_without_load_capability_does_not_install_probe(monkeypatch):
    for name in (
        "ATOM_STORE_LOOKUP_PROCESS",
        "ATOM_STORE_LEASE_KEEPER",
        "ATOM_STORE_KEEP_REACH",
    ):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("ATOM_STORE_ASYNC_RENEW", "0")
    scheduler = MooncakeStoreStateScheduler(state_tests._k3_config())
    try:
        state_tests._bind_state(scheduler, can_load=False)
        assert scheduler._lookup_client.backend.image_probe is None
        assert scheduler._lookup_client.backend._proc is None
    finally:
        scheduler.close()
