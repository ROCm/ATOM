# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The P/D tiers against a real ``mooncake_master`` on loopback: no GPU.

A prefill worker's puts go to the segments it names, in order -- its local
segment, then the decode tray's owners (``mooncake_store.spill_segments``) --
and nowhere else (``MC_MASTER_STRICT_PREFERRED_SEGMENTS=1``). The owners are
`store_owner.StoreOwner` under fixed ``host:port`` names, the client is the
offload's `MooncakeStoreClient` (its local segment in plain host memory here,
not pinned), and where a key landed is the master's replica descriptor of it.

The relay tests (``ATOM_TEST_MOONCAKE_RELAY=1``, a Mooncake with the device
relay's CPU test mode) run the D DRAM path as on MI455X, with host memory
standing in for the GPUs: the owner is the ``store_owner`` CLI in its own
process, the client stages through the relay with the worker's own settings
(device buffers, strict), and nothing may fall back to the plain transport.

Skipped where the image has no Mooncake; a Mooncake without strict placement
fails the strictness test.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time

import pytest

from atom.kv_transfer.offload.mooncake_store import client as store_client
from atom.kv_transfer.offload.mooncake_store import store_owner

if shutil.which("mooncake_master") is None:
    pytest.skip("no mooncake_master binary", allow_module_level=True)
pytest.importorskip("mooncake.store")

MIB = 1 << 20
OBJECT = 1 * MIB
# Mooncake refuses a segment under 16 MiB.
SEGMENT_MIB = 16
# UNAVAILABLE_IN_CURRENT_MODE: the strict relay's refusal.
UNAVAILABLE_IN_CURRENT_MODE = -1011
_RELAY_TEST_ENV = (
    "MC_STORE_DEVICE_RELAY_SIZE_MB",
    "MC_STORE_DEVICE_RELAY_SLOT_MB",
    "MC_STORE_DEVICE_RELAY_DEVICES",
    "MC_STORE_DEVICE_RELAY_DEVICE_SOURCE",
    "MC_STORE_DEVICE_RELAY_DEVICE_BUFFERS",
    "MC_STORE_DEVICE_RELAY_STRICT",
    "MC_STORE_DEVICE_RELAY_HOST_STAGING",
    "MC_STORE_DEVICE_RELAY_SAME_HOST",
    "MC_STORE_DEVICE_RELAY_SIM_DEVICE",
    "MC_STORE_DEVICE_RELAY_PEERS",
    "MC_STORE_DEVICE_RELAY_PORT",
    "MC_STORE_SEGMENT_DEVICE",
    "MC_STORE_PIN_MEMORY_MAX_BYTES",
    "MC_STORE_MEMCPY",
)
_STOPPED = re.compile(
    r"Device relay stopped: relayed (\d+) ops / (\d+) bytes \((\d+) from device "
    r"(?:buffers|memory)\), (\d+) fell back, (\d+) failed, (\d+) refused "
    r"\(strict\); served (\d+) requests"
)
relay_test = pytest.mark.skipif(
    os.environ.get("ATOM_TEST_MOONCAKE_RELAY", "") != "1",
    reason="ATOM_TEST_MOONCAKE_RELAY=1 and a Mooncake with the device relay's "
    "CPU test mode (MC_STORE_DEVICE_RELAY_HOST_STAGING)",
)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _clear_env(monkeypatch, *names):
    """Unset ``names`` for the test and put back afterwards what they were,
    whatever the code under test wrote to ``os.environ`` meanwhile."""
    for name in names:
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


class _Master:
    def __init__(self, log) -> None:
        self.rpc, self.http = _free_port(), _free_port()
        self.address = f"127.0.0.1:{self.rpc}"
        self.metadata = f"http://127.0.0.1:{self.http}/metadata"
        env = dict(os.environ, MC_MASTER_STRICT_PREFERRED_SEGMENTS="1")
        self.process = subprocess.Popen(
            [
                "mooncake_master",
                f"--rpc_port={self.rpc}",
                "--rpc_address=127.0.0.1",
                "--enable_http_metadata_server=true",
                f"--http_metadata_server_port={self.http}",
                "--http_metadata_server_host=127.0.0.1",
                "--default_kv_lease_ttl=200",
                # No eviction by fill level; a put that finds no room still
                # makes the master evict.
                "--eviction_high_watermark_ratio=1.0",
                "--metrics_port=0",
            ],
            stdout=subprocess.DEVNULL,
            stderr=log,
            env=env,
        )
        deadline = time.monotonic() + 20
        while True:
            try:
                socket.create_connection(("127.0.0.1", self.http), 0.2).close()
                return
            except OSError:
                if time.monotonic() > deadline or self.process.poll() is not None:
                    self.process.kill()
                    pytest.skip("mooncake_master did not start on loopback")
                time.sleep(0.1)

    def owner(self, segment_mib: int) -> store_owner.StoreOwner:
        """An owner in this process, plain tcp: no relay."""
        return store_owner.StoreOwner(
            master=self.address,
            metadata=self.metadata,
            host="127.0.0.1",
            port=_free_port(),
            segment_bytes=segment_mib * MIB,
            protocol="tcp",
        )

    def owner_process(self, tmp_path, name, segment_mib, relay_port=None):
        """The ``store_owner`` CLI in its own process, its relay staging in
        host memory (the CPU test mode); its relay service on ``relay_port``,
        or a port no client is told. Returns the process, its segment and log."""
        port = _free_port()
        ready, log = tmp_path / f"{name}.ready", tmp_path / f"{name}.log"
        env = {k: v for k, v in os.environ.items() if k not in _RELAY_TEST_ENV}
        env.update(
            MC_STORE_DEVICE_RELAY_HOST_STAGING="2",
            MC_STORE_DEVICE_RELAY_SAME_HOST="1",
            MC_STORE_DEVICE_RELAY_PORT=str(relay_port or _free_port()),
        )
        with open(log, "w") as out:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "atom.kv_transfer.offload.mooncake_store.store_owner",
                    "--master",
                    self.address,
                    "--metadata",
                    self.metadata,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--segment-gib",
                    str(segment_mib / 1024),
                    "--protocol",
                    "tcp",
                    "--relay-mib",
                    "8",
                    "--relay-slot-mib",
                    "1",
                    "--ready-file",
                    str(ready),
                    "--stats-interval",
                    "3600",
                ],
                stdout=out,
                stderr=subprocess.STDOUT,
                env=env,
            )
        deadline = time.monotonic() + 60
        while not (ready.exists() and ready.read_text().strip()):
            if process.poll() is not None or time.monotonic() > deadline:
                process.kill()
                raise AssertionError(f"{name} did not start: {log.read_text()[-2000:]}")
            time.sleep(0.1)
        return process, ready.read_text().strip(), log

    def client(
        self, segment_mib: int, spill, protocol="tcp"
    ) -> store_client.MooncakeStoreClient:
        return store_client.MooncakeStoreClient(
            local_hostname="127.0.0.1",
            metadata_server=self.metadata,
            master_server_addr=self.address,
            protocol=protocol,
            rdma_devices="",
            local_segment_bytes=segment_mib * MIB,
            spill_segments=tuple(spill),
        )

    def close(self) -> None:
        self.process.terminate()
        self.process.wait(timeout=20)


def _host_memory(nbytes):
    """The local segment's memory on a host without a GPU: not pinned."""
    memory = ctypes.create_string_buffer(int(nbytes))
    return memory, ctypes.addressof(memory)


@pytest.fixture
def master(tmp_path, monkeypatch):
    monkeypatch.setattr(store_client, "_alloc_pinned", _host_memory)
    log = open(tmp_path / "master.log", "w")  # noqa: SIM115
    started = _Master(log)
    closers = []
    started.closers = closers
    yield started
    for close in reversed(closers):
        with contextlib.suppress(Exception):  # teardown keeps going
            close()
    started.close()
    log.close()


def _stop(process) -> None:
    if process.poll() is None:
        process.send_signal(signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


def _buffer(client, nbytes):
    memory = ctypes.create_string_buffer(nbytes)
    client.register(ctypes.addressof(memory), nbytes)
    return memory


def _fill(memory, index):
    pattern = bytes([index % 251]) * OBJECT
    ctypes.memmove(ctypes.addressof(memory), pattern, OBJECT)
    return pattern


def _put_all(client, src, keys):
    codes = []
    for index, key in enumerate(keys):
        _fill(src, index)
        codes.append(client.put([key], [ctypes.addressof(src)], [OBJECT])[0])
    return codes


def _read_back(client, dst, keys):
    for index, key in enumerate(keys):
        ctypes.memset(ctypes.addressof(dst), 0xFF, OBJECT)
        assert client.get([key], [ctypes.addressof(dst)], [OBJECT])[0] == OBJECT
        assert (
            ctypes.string_at(ctypes.addressof(dst), OBJECT)
            == bytes([index % 251]) * OBJECT
        ), key


def _segment_of(client, keys):
    """The one segment each key's replica sits on, by the master's name for it."""
    desc = client._store.batch_get_replica_desc(list(keys))
    where = {}
    for key in keys:
        segments = {
            replica.get_memory_descriptor().buffer_descriptor.transport_endpoint
            for replica in desc[key]
        }
        assert len(segments) == 1, (key, segments)
        where[key] = segments.pop()
    return where


def _relay_stats(text):
    """The last ``Device relay stopped`` line: relayed ops, from device memory,
    fell back, failed, refused, served requests."""
    found = _STOPPED.findall(text)
    assert found, text[-2000:]
    ops, _, device, fell_back, failed, refused, served = map(int, found[-1])
    return {
        "relayed": ops,
        "device_buffers": device,
        "fell_back": fell_back,
        "failed": failed,
        "refused": refused,
        "served": served,
    }


def test_the_owner_mounts_under_its_fixed_name(master):
    owner = master.owner(SEGMENT_MIB)
    master.closers.append(owner.close)
    host, _, port = owner.segment.rpartition(":")
    assert host == "127.0.0.1" and port.isdigit()


def test_puts_fill_the_own_segment_then_spill_to_the_owner_and_read_back(master):
    owner = master.owner(4 * SEGMENT_MIB)
    master.closers.append(owner.close)
    client = master.client(SEGMENT_MIB, [owner.segment])
    master.closers.append(client.close)
    assert client.preferred_segments() == [client.preferred_segment, owner.segment]
    src, dst = _buffer(client, OBJECT), _buffer(client, OBJECT)
    keys = [f"spill/{i}" for i in range(2 * SEGMENT_MIB + 8)]
    # The own segment cannot hold them all: the rest spill.
    assert _put_all(client, src, keys) == [0] * len(keys)
    _read_back(client, dst, keys)
    # The own segment took the first keys, the owner every later one.
    where = _segment_of(client, keys)
    on_own = [where[key] == client.preferred_segment for key in keys]
    assert set(where.values()) == {client.preferred_segment, owner.segment}, where
    first_spilled = on_own.index(False)
    assert 0 < first_spilled <= SEGMENT_MIB, on_own
    assert not any(on_own[first_spilled:]), on_own


def test_placement_is_strict_a_segment_not_named_takes_nothing(master):
    named = master.owner(SEGMENT_MIB)
    master.closers.append(named.close)
    stranger = master.owner(4 * SEGMENT_MIB)
    master.closers.append(stranger.close)
    client = master.client(SEGMENT_MIB, [named.segment])
    master.closers.append(client.close)
    src = _buffer(client, OBJECT)
    keys = [f"strict/{i}" for i in range(3 * SEGMENT_MIB)]
    codes = _put_all(client, src, keys)
    # Once the two named segments are full a put fails rather than land on the
    # stranger's segment, four times their size. (A failed allocation makes
    # the master evict, so a later put may find room again, and some earlier
    # keys are gone.)
    assert codes[0] == 0 and any(code < 0 for code in codes), codes
    present = [
        key for key, code in zip(keys, client.exists(keys), strict=True) if code == 1
    ]
    where = _segment_of(client, present)
    assert present, codes
    assert set(where.values()) <= {client.preferred_segment, named.segment}, where


def test_an_unmounted_spill_segment_is_skipped_not_fatal(master):
    """A named owner that is down (not up yet, restarted, gone) costs only its
    room: puts go on to the next named segment."""
    gone = master.owner(SEGMENT_MIB)
    gone_name = gone.segment
    gone.close()
    live = master.owner(4 * SEGMENT_MIB)
    master.closers.append(live.close)
    client = master.client(SEGMENT_MIB, [gone_name, live.segment])
    master.closers.append(client.close)
    src = _buffer(client, OBJECT)
    keys = [f"skip/{i}" for i in range(2 * SEGMENT_MIB)]
    assert _put_all(client, src, keys) == [0] * len(keys)
    where = _segment_of(client, keys)
    assert gone_name not in where.values(), where
    assert live.segment in where.values(), where


def _relay_requester_env(monkeypatch, peers: str) -> None:
    """The worker's relay settings (`_prepare_relay_environment`: device
    buffers, strict), with host memory for the GPUs: every buffer of this
    process counts as device memory, the KV pool's path."""
    from atom.kv_transfer.offload.mooncake_store.worker import (
        _prepare_relay_environment,
    )

    _clear_env(monkeypatch, *_RELAY_TEST_ENV)
    _prepare_relay_environment(8, 1, None)
    monkeypatch.setenv("MC_STORE_DEVICE_RELAY_HOST_STAGING", "2")
    monkeypatch.setenv("MC_STORE_DEVICE_RELAY_SAME_HOST", "1")
    monkeypatch.setenv("MC_STORE_DEVICE_RELAY_SIM_DEVICE", "1")
    monkeypatch.setenv("MC_STORE_DEVICE_RELAY_PEERS", peers)
    monkeypatch.setenv("MC_STORE_MEMCPY", "1")


@relay_test
def test_spill_moves_through_the_device_relay_and_nothing_falls_back(
    master, tmp_path, monkeypatch, capfd
):
    relay_port = _free_port()
    owner, segment, log = master.owner_process(
        tmp_path, "owner", 4 * SEGMENT_MIB, relay_port
    )
    master.closers.append(lambda: _stop(owner))
    _relay_requester_env(monkeypatch, f"{segment}=127.0.0.1:{relay_port}")
    client = master.client(SEGMENT_MIB, [segment])
    master.closers.append(client.close)
    src, dst = _buffer(client, OBJECT), _buffer(client, OBJECT)
    keys = [f"relay/{i}" for i in range(2 * SEGMENT_MIB + 8)]
    assert _put_all(client, src, keys) == [0] * len(keys)
    _read_back(client, dst, keys)
    where = _segment_of(client, keys)
    spilled = [key for key in keys if where[key] == segment]
    assert spilled and set(where.values()) == {client.preferred_segment, segment}, where
    client.close()
    mine = _relay_stats(capfd.readouterr().err)
    # Every spilled put and get went through the relay, from the "device"
    # buffers, and none fell back to the plain transport.
    assert mine["relayed"] >= 2 * len(spilled), mine
    assert mine["device_buffers"] >= 2 * len(spilled), mine
    assert (mine["fell_back"], mine["failed"], mine["refused"]) == (0, 0, 0), mine
    _stop(owner)
    theirs = _relay_stats(log.read_text())
    assert theirs["served"] >= 2 * len(spilled), theirs


@relay_test
def test_strict_relay_refuses_an_owner_it_cannot_relay_to(
    master, tmp_path, monkeypatch, capfd
):
    # An owner whose relay service this client is not told of: the plain
    # transport (the NIC, between trays) is the only other way to it.
    owner, segment, _ = master.owner_process(tmp_path, "unreachable", SEGMENT_MIB)
    master.closers.append(lambda: _stop(owner))
    _relay_requester_env(monkeypatch, f"{segment}=127.0.0.1:{_free_port()}")
    client = master.client(0, [segment])
    master.closers.append(client.close)
    src = _buffer(client, OBJECT)
    assert _put_all(client, src, ["refused/0"]) == [UNAVAILABLE_IN_CURRENT_MODE]
    client.close()
    mine = _relay_stats(capfd.readouterr().err)
    assert mine["refused"] >= 1 and mine["fell_back"] == 0, mine
