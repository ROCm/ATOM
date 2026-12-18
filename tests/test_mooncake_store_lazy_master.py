# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The Mooncake master semantics ``mooncake_store.save_policy: lazy`` relies
on, against a real ``mooncake_master`` over tcp on loopback: no GPU, no RDMA.

A lookup's ``batch_is_exist`` leases every group it finds, which keeps the
group's objects from removal until the lease ends (so a duplicate-first
removal would bounce) and moves them back in the eviction order; the lazy
scheduler reads that Store from where the HBM hit ends. Skipped where the
image has no Mooncake. A test starts its own master and one owner; about
two seconds each, the eviction tests five to seven.
"""

from __future__ import annotations

import ctypes
import shutil
import socket
import subprocess
import time

import pytest
from test_mooncake_store_offload import _config as _store_config
from test_mooncake_store_offload import _extra, aiter_arch  # noqa: F401  # fixtures

from atom.kv_transfer.offload.mooncake_store import client as store_client
from atom.kv_transfer.offload.mooncake_store import keys
from atom.kv_transfer.offload.mooncake_store.lazy import (
    LazyMooncakeStoreOffloadScheduler,
)
from atom.kv_transfer.offload.mooncake_store.scheduler import prompt_chunk_hashes
from atom.model_engine.sequence import Sequence
from atom.sampling_params import SamplingParams

if shutil.which("mooncake_master") is None:
    pytest.skip("no mooncake_master binary", allow_module_level=True)
mooncake_store = pytest.importorskip("mooncake.store")

BLOCK = 4
OBJECT = 256 << 10


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class _Master:
    """A master with an HTTP metadata server and one owner segment."""

    def __init__(self, log, *, lease_ms, eviction_ratio, segment_mib) -> None:
        self.rpc, self.http = _free_port(), _free_port()
        self.address = f"127.0.0.1:{self.rpc}"
        self.metadata = f"http://127.0.0.1:{self.http}/metadata"
        self.process = subprocess.Popen(
            [
                "mooncake_master",
                f"--rpc_port={self.rpc}",
                "--rpc_address=127.0.0.1",
                "--enable_http_metadata_server=true",
                f"--http_metadata_server_port={self.http}",
                "--http_metadata_server_host=127.0.0.1",
                f"--default_kv_lease_ttl={lease_ms}",
                "--eviction_high_watermark_ratio=0.89",
                f"--eviction_ratio={eviction_ratio}",
                "--metrics_port=0",
            ],
            stdout=subprocess.DEVNULL,
            stderr=log,
        )
        deadline = time.monotonic() + 20
        while True:
            try:
                socket.create_connection(("127.0.0.1", self.http), 0.2).close()
                break
            except OSError:
                if time.monotonic() > deadline or self.process.poll() is not None:
                    self.process.kill()
                    pytest.skip("mooncake_master did not start on loopback")
                time.sleep(0.1)
        self.owner = mooncake_store.MooncakeDistributedStore()
        rc = self.owner.setup(
            "127.0.0.1", self.metadata, segment_mib << 20, 0, "tcp", "", self.address
        )
        assert rc == 0, f"owner setup {rc}"

    def client(self) -> store_client.MooncakeStoreClient:
        """The offload's own client wrapper, a pure client of this master."""
        return store_client.MooncakeStoreClient(
            local_hostname="127.0.0.1",
            metadata_server=self.metadata,
            master_server_addr=self.address,
            protocol="tcp",
            rdma_devices="",
        )

    def close(self) -> None:
        self.owner.close()
        self.process.terminate()
        self.process.wait(timeout=20)


@pytest.fixture
def start_master(tmp_path):
    started = []

    def start(*, lease_ms=1000, eviction_ratio=0.05, segment_mib=16):
        log = open(tmp_path / f"master{len(started)}.log", "w")  # noqa: SIM115
        master = _Master(
            log,
            lease_ms=lease_ms,
            eviction_ratio=eviction_ratio,
            segment_mib=segment_mib,
        )
        started.append((master, log))
        return master

    yield start
    for master, log in started:
        master.close()
        log.close()


class _Buffer:
    """One registered host buffer every put of a test reads from."""

    def __init__(self, client, nbytes=OBJECT) -> None:
        self.memory = ctypes.create_string_buffer(nbytes)
        self.ptr = ctypes.addressof(self.memory)
        self.nbytes = nbytes
        client.register(self.ptr, nbytes)

    def put(self, client, keys_, group_ids=None, size=None):
        size = self.nbytes if size is None else size
        return client.put(
            list(keys_),
            [self.ptr] * len(keys_),
            [size] * len(keys_),
            group_ids=group_ids,
        )


def test_a_lookups_lease_covers_its_group_and_bounces_a_removal(start_master):
    master = start_master(lease_ms=1000)
    client = master.client()
    try:
        buffer = _Buffer(client, 4096)
        assert buffer.put(client, ["a/0", "a/1"], ["group/a", "group/a"]) == [0, 0]
        store = client._store
        # A put leases nothing.
        assert buffer.put(client, ["b"]) == [0]
        assert store.batch_remove(["b"], False) == [0]
        # A lookup of one member leases the group: the other is not removed.
        assert client.exists(["a/0"]) == [1]
        assert store.batch_remove(["a/1"], False) == [store_client.OBJECT_HAS_LEASE]
        time.sleep(1.2)
        assert store.batch_remove(["a/1"], False) == [0]  # one member, not both
        assert client.exists(["a/0", "a/1"]) == [1, 0]
        # A probe without a policy leases nothing.
        assert buffer.put(client, ["c"]) == [0]
        assert store.batch_probe_key(["c"]) == [1]
        assert store.batch_remove(["c"], False) == [0]
    finally:
        client.close()


def _put_until_eviction(client, buffer, watched: list[str]) -> list[str]:
    """Put new objects until the master evicts one of `watched`; the ones it
    evicted, once its round had half a second to finish."""
    for index in range(60):
        if buffer.put(client, [f"new{index}"]) != [0]:
            time.sleep(0.3)
            buffer.put(client, [f"new{index}"])
        present = client._store.batch_probe_key(watched)
        if any(code != 1 for code in present):
            time.sleep(0.5)
            present = client._store.batch_probe_key(watched)
            return [k for k, code in zip(watched, present, strict=True) if code != 1]
    return []


def test_a_lookup_moves_what_it_found_back_in_the_eviction_order(start_master):
    """Twenty objects of a 64-object segment, ten of them looked up; the lease
    ends; new puts reach the watermark. The ten nobody looked up go before the
    others, whose put was as old."""
    master = start_master(lease_ms=1000, eviction_ratio=0.05, segment_mib=16)
    client = master.client()
    try:
        buffer = _Buffer(client)
        old = [f"old{i}" for i in range(20)]
        for key in old:
            assert buffer.put(client, [key]) == [0]
        looked, untouched = old[:10], old[10:]
        assert client.exists(looked) == [1] * 10
        time.sleep(1.3)  # the lease is over; its place in the order stays
        evicted = _put_until_eviction(client, buffer, old)
        assert evicted, "the puts never reached the watermark"
        # The master evicts in rounds, on its own thread: the first may not be
        # over when the probe looks. In whatever it evicted so far, nothing
        # looked up went while something nobody asked about stayed.
        if set(looked) & set(evicted):
            assert set(untouched) <= set(evicted)
        assert len(set(looked) & set(evicted)) < len(looked) // 2
    finally:
        client.close()


def test_a_lookups_lease_keeps_what_it_found_from_eviction(start_master):
    """While a lookup's lease lasts, nothing it found is evicted: what a lazy
    lookup's presence says is held stays held for as long as the scheduler
    reads it (`mooncake_store.lease_ttl_s`)."""
    master = start_master(lease_ms=10000, eviction_ratio=0.05, segment_mib=16)
    client = master.client()
    try:
        buffer = _Buffer(client)
        old = [f"old{i}" for i in range(20)]
        for key in old:
            assert buffer.put(client, [key]) == [0]
        looked = old[:10]
        assert client.exists(looked) == [1] * 10
        started = time.monotonic()
        evicted = _put_until_eviction(client, buffer, old)
        assert time.monotonic() - started < 9, "the lease ran out first"
        assert evicted, "the puts never reached the watermark"
        assert not set(looked) & set(evicted)
    finally:
        client.close()


def test_the_lazy_scheduler_reads_the_real_store_from_the_hbm_hit(start_master):
    master = start_master(lease_ms=2000)
    config = _store_config(
        extra=_extra(
            master=master.address,
            metadata=master.metadata,
            local_hostname="127.0.0.1",
            chunk_tokens=BLOCK,
            save_policy="lazy",
            lease_ttl_s=2,
        ),
        kv_cache_block_size=BLOCK,
        max_num_batched_tokens=2 * BLOCK,
    )
    sched = LazyMooncakeStoreOffloadScheduler(config)
    sched._min_load_tokens = 0
    client = master.client()
    try:
        seq = Sequence(
            list(range(6 * BLOCK + 1)), BLOCK, sampling_params=SamplingParams()
        )
        hashes = prompt_chunk_hashes(seq, BLOCK)
        namespace = sched._namespace
        # What demotions of chunks 2-4 put: rank 0 of 1, each in its group.
        stored = keys.chunk_keys(namespace, 0, 1, hashes, 2, 5)
        groups = keys.chunk_group_ids(namespace, hashes, 2, 5)
        buffer = _Buffer(client, 4096)
        assert buffer.put(client, stored, groups) == [0, 0, 0]
        seq.offload_hbm_probe_tokens = 2 * BLOCK
        sched.prefetch_lookups([seq])
        with sched._lookup_client.lock:
            future = sched._lookup_client.pending[str(seq.id)]
        future.result(timeout=30)
        assert sched.get_num_new_matched_tokens(seq) == (5 * BLOCK, True)
        # HBM ends at chunk 1, which the Store lacks: no hit at all.
        seq.offload_hbm_probe_tokens = BLOCK
        assert sched.get_num_new_matched_tokens(seq) == (0, False)
        # The query leased what it found: removing it now bounces.
        assert client._store.batch_remove([stored[0]], False) == [
            store_client.OBJECT_HAS_LEASE
        ]
    finally:
        sched.close()
        client.close()
