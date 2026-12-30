# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The image embedding transfer interface and its Mooncake backend: E's pool
and P's read, over a fake Mooncake TransferEngine."""

import ctypes
import os
from types import SimpleNamespace

import pytest
import torch

from atom.ec_transfer import EcStoreFull, create_reader, create_writer
from atom.ec_transfer import mooncake as ec
from atom.utils import mooncake_hca, mooncake_transfer

LEASE_S = 10.0


class FakeEngine:
    """Moves bytes between registered regions of engines in this process."""

    def __init__(self, sessions):
        self.sessions = sessions
        self.regions = []
        self.init_args = None
        self.fail_reads = False

    def initialize(self, ip, metadata, protocol, ib_device):
        self.init_args = (ip, metadata, protocol, ib_device)
        self.forced_tcp = os.environ.get("MC_FORCE_TCP")  # as Mooncake reads it
        self.port = 17000 + len(self.sessions)
        self.sessions[f"{ip}:{self.port}"] = self
        return 0

    def get_rpc_port(self):
        return self.port

    def register_memory(self, ptr, length):
        self.regions.append((ptr, length))
        return 0

    def unregister_memory(self, ptr):
        self.regions = [(p, n) for p, n in self.regions if p != ptr]
        return 0

    def _registered(self, ptr, length):
        return any(p <= ptr and ptr + length <= p + n for p, n in self.regions)

    def transfer_sync_read(self, session, dst, src, length):
        peer = self.sessions.get(session)
        if self.fail_reads or peer is None:
            return -1
        assert self._registered(dst, length) and peer._registered(src, length)
        ctypes.memmove(dst, src, length)
        return 0


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def engines(monkeypatch):
    sessions = {}
    made = []

    def make_engine():
        made.append(FakeEngine(sessions))
        return made[-1]

    monkeypatch.setattr(ec, "MOONCAKE_AVAILABLE", True)
    monkeypatch.setattr(ec, "TransferEngine", make_engine, raising=False)
    monkeypatch.setattr(ec, "get_ip", lambda: "192.0.2.7")
    monkeypatch.setenv("ATOM_MOONCAKE_IB_DEVICE", "rocep139s0")
    monkeypatch.setenv("ATOM_EC_LEASE_S", str(LEASE_S))
    # Set first so the TCP case's own write is undone too.
    monkeypatch.setenv("MC_FORCE_TCP", "false")
    monkeypatch.delenv("MC_FORCE_TCP")
    return made


def writer(pool_bytes, slots=16, **kwargs):
    """A writer whose pool is ``pool_bytes`` after a table of ``slots``."""
    region = ec.slot_table_bytes(slots) + pool_bytes
    return ec.MooncakeEcWriter(region, "cpu", slots=slots, **kwargs)


def with_mooncake(params, **fields):
    return {**params, "mooncake": {**params["mooncake"], **fields}}


def rows(seed, n=4, hidden=32):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, hidden, generator=g).to(torch.bfloat16)


def test_p_reads_stored_rows_until_lease_expires_and_slot_is_reused(engines):
    clock = Clock()
    # Room for one 4 x 32 bf16 entry only: the next put must reuse its slot.
    pool = writer(320, clock=clock)
    reader = ec.MooncakeEcReader(1024, "cpu")
    stored = rows(1)
    params = pool.put(11, stored)

    got = reader.get(params, 11, torch.bfloat16)
    assert torch.equal(got, stored)

    clock.now += LEASE_S
    params2 = pool.put(12, rows(2))
    assert params2["mooncake"]["address"] == params["mooncake"]["address"]
    assert reader.get(params, 11, torch.bfloat16) is None
    assert torch.equal(reader.get(params2, 12, torch.bfloat16), rows(2))


def test_read_racing_a_slot_reuse_sees_a_given_up_slot(engines, monkeypatch):
    clock = Clock()
    pool = writer(320, clock=clock)
    reader = ec.MooncakeEcReader(1024, "cpu")
    params = pool.put(11, rows(1))

    # P reads the old entry at E's first sync of the reuse: the victim's slot
    # is zeroed, its old rows not yet overwritten.
    mid_overwrite = []

    def sync(buf):
        if buf is pool._region and not mid_overwrite:
            mid_overwrite.append(reader.get(params, 11, torch.bfloat16))

    monkeypatch.setattr(ec, "_sync", sync)
    clock.now += LEASE_S
    pool.put(12, rows(2))
    assert mid_overwrite[0] is None


def test_full_pool_raises_and_keeps_entries_inside_their_lease(engines):
    clock = Clock()
    pool = writer(320, clock=clock)
    reader = ec.MooncakeEcReader(1024, "cpu")
    params = pool.put(11, rows(1))

    clock.now += LEASE_S - 0.5
    with pytest.raises(EcStoreFull):
        pool.put(12, rows(2))
    with pytest.raises(EcStoreFull):
        pool.put(13, rows(3, n=100))
    assert torch.equal(reader.get(params, 11, torch.bfloat16), rows(1))


def test_space_is_reused_oldest_first(engines):
    clock = Clock()
    # Three 256-byte entries fill the pool.
    pool = writer(768, clock=clock)
    reader = ec.MooncakeEcReader(1024, "cpu")
    first = pool.put(1, rows(1))
    clock.now += 1
    second = pool.put(2, rows(2))
    clock.now += 1
    third = pool.put(3, rows(3))

    # Only the first entry is past its lease: it alone gives way.
    clock.now = 1000.0 + LEASE_S + 0.5
    fourth = pool.put(4, rows(4))
    assert fourth["mooncake"]["address"] == first["mooncake"]["address"]
    assert reader.get(first, 1, torch.bfloat16) is None
    for params, seed in ((second, 2), (third, 3), (fourth, 4)):
        assert torch.equal(reader.get(params, seed, torch.bfloat16), rows(seed))
    with pytest.raises(EcStoreFull):
        pool.put(5, rows(5))


def test_read_returns_none_on_foreign_seed_or_failed_read(engines):
    pool = writer(1024, clock=Clock())
    reader = ec.MooncakeEcReader(1024, "cpu")
    params = pool.put(11, rows(1))

    assert reader.get(params, 99, torch.bfloat16) is None
    assert (
        reader.get(with_mooncake(params, session="192.0.2.9:1"), 11, torch.bfloat16)
        is None
    )
    engines[-1].fail_reads = True
    assert reader.get(params, 11, torch.bfloat16) is None


@pytest.fixture
def timed_out(monkeypatch):
    """Every transfer takes as long as Mooncake's default timeout."""
    monkeypatch.delenv("MC_TRANSFER_TIMEOUT", raising=False)
    monkeypatch.delenv("MC_SLICE_TIMEOUT", raising=False)
    monkeypatch.setattr(mooncake_transfer.CallClock, "seconds", lambda _self: 30.0)


def test_a_late_read_never_reaches_the_rows_of_the_next(
    engines, timed_out, monkeypatch
):
    """Mooncake gives up on a read without cancelling it. The rows land while the
    next entry's lie in the buffer."""
    pool = writer(4096, clock=Clock())
    reader = ec.MooncakeEcReader(1024, "cpu")
    first, second = pool.put(11, rows(1)), pool.put(12, rows(2))
    engine = engines[-1]
    read = engine.transfer_sync_read
    late = []

    def read_in_time(session, dst, src, length):
        ret = read(session, dst, src, length)
        if late and length == ec._SLOT:  # the last read before the rows are copied
            read(*late.pop())
        return ret

    monkeypatch.setattr(
        engine, "transfer_sync_read", lambda *args: late.append(args) or -1
    )
    assert reader.get(first, 11, torch.bfloat16) is None
    monkeypatch.setattr(engine, "transfer_sync_read", read_in_time)
    monkeypatch.setattr(mooncake_transfer.CallClock, "seconds", lambda _self: 0.1)
    assert torch.equal(reader.get(second, 12, torch.bfloat16), rows(2))
    assert not late  # it landed, in memory that is still registered
    # The new buffer stays in use.
    assert torch.equal(reader.get(first, 11, torch.bfloat16), rows(1))
    assert len(engine.regions) == 2


def test_a_reader_retires_only_so_many_buffers(engines, timed_out):
    pool = writer(4096, clock=Clock())
    reader = ec.MooncakeEcReader(1024, "cpu")
    params = pool.put(11, rows(1))
    engine = engines[-1]
    engine.fail_reads = True
    for _ in range(ec.MAX_RETIRED_BUFFERS):
        assert reader.get(params, 11, torch.bfloat16) is None
    assert len(engine.regions) == ec.MAX_RETIRED_BUFFERS

    engine.fail_reads = False
    assert reader.get(params, 11, torch.bfloat16) is None
    assert reader.fallbacks == {
        "read failed (ret=-1)": ec.MAX_RETIRED_BUFFERS,
        f"{ec.MAX_RETIRED_BUFFERS} read buffers may still be written": 1,
    }
    assert len(engine.regions) == ec.MAX_RETIRED_BUFFERS


def _set_timeouts(monkeypatch, transfer_timeout, slice_timeout, call_seconds):
    """Mooncake's two settings, None for unset, and how long every read takes."""
    for name, value in (
        ("MC_TRANSFER_TIMEOUT", transfer_timeout),
        ("MC_SLICE_TIMEOUT", slice_timeout),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    monkeypatch.setattr(
        mooncake_transfer.CallClock, "seconds", lambda _self: call_seconds
    )


@pytest.mark.parametrize(
    ("transfer_timeout", "slice_timeout", "call_seconds"),
    [
        (None, None, 5.0),
        ("300", None, 30.0),
        ("300", "60", 30.0),
        (None, "0", 5.0),  # Mooncake ignores it
    ],
)
def test_a_read_that_fails_before_the_timeout_keeps_the_buffer(
    engines, monkeypatch, transfer_timeout, slice_timeout, call_seconds
):
    """An encoder that is gone: Mooncake gives up on the handshake after 5 s, with
    nothing posted. The reads from a healthy one go on."""
    _set_timeouts(monkeypatch, transfer_timeout, slice_timeout, call_seconds)
    pool = writer(4096, clock=Clock())
    reader = ec.MooncakeEcReader(1024, "cpu")
    params = pool.put(11, rows(1))
    gone = with_mooncake(params, session="192.0.2.9:1")
    for _ in range(ec.MAX_RETIRED_BUFFERS + 1):
        assert reader.get(gone, 11, torch.bfloat16) is None
    assert torch.equal(reader.get(params, 11, torch.bfloat16), rows(1))
    assert len(engines[-1].regions) == 1


@pytest.mark.parametrize(
    ("transfer_timeout", "slice_timeout", "call_seconds"),
    [("5", None, 5.0), (None, "5", 5.0), ("300", "60", 60.0), ("5", "60", 5.0)],
)
def test_a_read_that_took_the_shorter_timeout_retires_the_buffer(
    engines, monkeypatch, transfer_timeout, slice_timeout, call_seconds
):
    _set_timeouts(monkeypatch, transfer_timeout, slice_timeout, call_seconds)
    pool = writer(4096, clock=Clock())
    reader = ec.MooncakeEcReader(1024, "cpu")
    params = pool.put(11, rows(1))
    engines[-1].fail_reads = True
    assert reader.get(params, 11, torch.bfloat16) is None
    engines[-1].fail_reads = False
    monkeypatch.setattr(mooncake_transfer.CallClock, "seconds", lambda _self: 0.1)
    assert torch.equal(reader.get(params, 11, torch.bfloat16), rows(1))
    assert len(engines[-1].regions) == 2


def test_a_read_mooncake_may_have_tried_twice_is_the_last_into_its_buffer(
    engines, monkeypatch
):
    """With MC_SLICE_TIMEOUT Mooncake gives up on a slow try, does not cancel it, and
    succeeds with the next."""
    _set_timeouts(monkeypatch, None, "5", 5.0)
    pool = writer(4096, clock=Clock())
    reader = ec.MooncakeEcReader(1024, "cpu")
    first, second = pool.put(11, rows(1)), pool.put(12, rows(2))
    engine = engines[-1]
    read = engine.transfer_sync_read
    tries = []
    monkeypatch.setattr(
        engine, "transfer_sync_read", lambda *args: tries.append(args) or read(*args)
    )
    # The first try may write these rows too, once E has given their space away.
    assert reader.get(first, 11, torch.bfloat16) is None
    assert reader.fallbacks == {"read slow enough for a second try": 1}
    assert len(tries) == 1  # not the slot any more
    assert len(reader._retired_buffers) == 1

    def read_in_time(session, dst, src, length):
        ret = read(session, dst, src, length)
        if length == ec._SLOT:  # the last read before the rows are copied
            read(*tries[0])
        return ret

    monkeypatch.setattr(engine, "transfer_sync_read", read_in_time)
    monkeypatch.setattr(mooncake_transfer.CallClock, "seconds", lambda _self: 0.1)
    assert torch.equal(reader.get(second, 12, torch.bfloat16), rows(2))
    assert len(engine.regions) == 2


def test_a_slot_read_that_timed_out_retires_the_buffer_too(engines, monkeypatch):
    took = {}
    monkeypatch.setattr(
        mooncake_transfer.CallClock, "seconds", lambda _self: took["seconds"]
    )
    pool = writer(4096, clock=Clock())
    reader = ec.MooncakeEcReader(1024, "cpu")
    params = pool.put(11, rows(1))
    engine = engines[-1]
    read = engine.transfer_sync_read

    def stall_the_slot(session, dst, src, length):
        took["seconds"] = 30.0 if length == ec._SLOT else 0.1
        return -1 if length == ec._SLOT else read(session, dst, src, length)

    with monkeypatch.context() as patch:
        patch.setattr(engine, "transfer_sync_read", stall_the_slot)
        assert reader.get(params, 11, torch.bfloat16) is None
    took["seconds"] = 0.1
    assert torch.equal(reader.get(params, 11, torch.bfloat16), rows(1))
    assert len(engine.regions) == 2


def test_a_retired_buffer_is_replaced_once_memory_allows(
    engines, timed_out, monkeypatch
):
    pool = writer(4096, clock=Clock())
    reader = ec.MooncakeEcReader(1024, "cpu")
    params = pool.put(11, rows(1))
    engine = engines[-1]
    engine.fail_reads = True
    assert reader.get(params, 11, torch.bfloat16) is None
    engine.fail_reads = False
    monkeypatch.setattr(mooncake_transfer.CallClock, "seconds", lambda _self: 0.1)
    with monkeypatch.context() as patch:
        patch.setattr(engine, "register_memory", lambda *_: -1)
        assert reader.get(params, 11, torch.bfloat16) is None
    assert torch.equal(reader.get(params, 11, torch.bfloat16), rows(1))


@pytest.mark.parametrize(
    ("max_wr", "num_buffers"),
    [
        ("17", 1),  # a part of 64 bytes is posted whole or not at all
        ("8", 2),  # nothing is
    ],
)
def test_a_read_that_fails_at_once_keeps_a_buffer_it_cannot_write(
    engines, monkeypatch, max_wr, num_buffers
):
    monkeypatch.setenv("MC_MAX_WR", max_wr)
    monkeypatch.setenv("MC_SLICE_SIZE", "64")
    pool = writer(4096, clock=Clock())
    reader = ec.MooncakeEcReader(1024, "cpu")
    params = pool.put(11, rows(1))  # 256 bytes
    engine = engines[-1]
    read = engine.transfer_sync_read
    lengths = []

    def fail_the_last_part(session, dst, src, length):
        lengths.append(length)
        return -1 if sum(lengths) == 256 else read(session, dst, src, length)

    monkeypatch.setattr(engine, "transfer_sync_read", fail_the_last_part)
    assert reader.get(params, 11, torch.bfloat16) is None
    assert lengths == ([64] * 4 if max_wr == "17" else [256])
    monkeypatch.setattr(engine, "transfer_sync_read", read)
    assert torch.equal(reader.get(params, 11, torch.bfloat16), rows(1))
    assert len(engine.regions) == num_buffers


def test_the_parts_of_a_read_get_the_time_of_one_together(engines, monkeypatch):
    for name in ("MC_TRANSFER_TIMEOUT", "MC_SLICE_TIMEOUT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MC_MAX_WR", "17")
    monkeypatch.setenv("MC_SLICE_SIZE", "64")
    now = [0.0]
    clock = SimpleNamespace(monotonic=lambda: now[0], time=lambda: now[0])
    monkeypatch.setattr(mooncake_transfer, "time", clock)
    pool = writer(4096, clock=Clock())
    reader = ec.MooncakeEcReader(1024, "cpu")
    params = pool.put(11, rows(1))  # four parts
    engine = engines[-1]
    read = engine.transfer_sync_read
    lengths = []

    def slow(session, dst, src, length):
        now[0] += 10.0
        lengths.append(length)
        return read(session, dst, src, length)

    monkeypatch.setattr(engine, "transfer_sync_read", slow)
    assert reader.get(params, 11, torch.bfloat16) is None
    assert lengths == [64] * 3
    assert not reader._retired_buffers  # each part ended in time


def test_reader_grows_to_fit_larger_rows(engines):
    pool = writer(4096, clock=Clock())
    reader = ec.MooncakeEcReader(64, "cpu", max_bytes=4096)
    params = pool.put(11, rows(1))
    old_ptr = reader._buf.data_ptr()

    assert torch.equal(reader.get(params, 11, torch.bfloat16), rows(1))
    # Only the grown buffer stays registered.
    assert engines[-1].regions == [(reader._buf.data_ptr(), reader._buf.numel())]
    assert reader._buf.data_ptr() != old_ptr
    assert reader._buf.numel() - 32 >= params["mooncake"]["length"]


def test_reader_doubles_when_it_grows(engines):
    pool = writer(4096, clock=Clock())
    reader = ec.MooncakeEcReader(200, "cpu", max_bytes=4096)
    params = pool.put(11, rows(1))  # 256 bytes of rows

    assert torch.equal(reader.get(params, 11, torch.bfloat16), rows(1))
    assert reader._buf.numel() - 32 == 400


def test_reader_refuses_rows_past_its_limit(engines):
    pool = writer(4096, clock=Clock())
    reader = ec.MooncakeEcReader(64, "cpu")
    params = pool.put(11, rows(1))
    assert reader.get(params, 11, torch.bfloat16) is None
    assert reader._buf.numel() - 32 == 64


def test_reader_syncs_the_grown_buffer_before_the_nic_writes_it(engines, monkeypatch):
    pool = writer(4096, clock=Clock())
    reader = ec.MooncakeEcReader(64, "cpu", max_bytes=4096)
    handle = pool.put(11, rows(1))
    old = reader._buf
    synced = []
    monkeypatch.setattr(ec, "_sync", synced.append)
    engine = reader._engine
    read = engine.transfer_sync_read

    def checked_read(*a):
        # The zero fill of the buffer the NIC writes has been synced.
        assert synced and synced[-1] is reader._buf is not old
        return read(*a)

    monkeypatch.setattr(engine, "transfer_sync_read", checked_read)
    assert torch.equal(reader.get(handle, 11, torch.bfloat16), rows(1))


def test_reader_failing_to_grow_keeps_its_buffer(engines, monkeypatch):
    pool = writer(4096, clock=Clock())
    reader = ec.MooncakeEcReader(64, "cpu", max_bytes=4096)
    params = pool.put(11, rows(1))
    buf = reader._buf
    monkeypatch.setattr(engines[-1], "register_memory", lambda *_: -1)

    assert reader.get(params, 11, torch.bfloat16) is None
    assert reader._buf is buf


def test_pool_registers_on_the_configured_device(engines):
    pool = writer(1024, clock=Clock())
    engine = engines[0]
    assert engine.init_args == ("192.0.2.7", "P2PHANDSHAKE", "rdma", "rocep139s0")
    # One registration: the slot table, then the pool.
    assert engine.regions == [(pool._region.data_ptr(), 16 * 32 + 1024)]
    assert pool.session == "192.0.2.7:17000"


def test_pool_registers_on_every_configured_device(engines, monkeypatch):
    monkeypatch.setenv("ATOM_MOONCAKE_IB_DEVICE", "rocep139s0, rocep140s0,rocep139s0")
    writer(1024, clock=Clock())
    assert engines[0].init_args[3] == "rocep139s0,rocep140s0"


def test_engine_without_configured_device_uses_the_gpu_local_hca(engines, monkeypatch):
    # The HCA on the GPU's PCIe switch, found from its PCI address, as the KV
    # connector picks it: HIP's ordinal is not PCI order.
    monkeypatch.delenv("ATOM_MOONCAKE_IB_DEVICE")
    monkeypatch.setattr(ec, "gpu_pci_bdf", {1: "0000:05:00.0"}.__getitem__)
    monkeypatch.setattr(
        mooncake_hca, "rail_rdma_device", {"0000:05:00.0": "rdma0"}.__getitem__
    )
    engine, _ = ec._open_engine(torch.device("cuda", 1), "rdma")
    assert engine.init_args[3] == "rdma0"


def test_pool_on_tcp_registers_no_hca(engines, monkeypatch):
    writer(1024, protocol="tcp", clock=Clock())
    assert engines[0].init_args[2:] == ("tcp", "")
    # forced while it initializes, and only then: a later engine follows its own
    assert engines[0].forced_tcp == "true"
    assert "MC_FORCE_TCP" not in os.environ


def test_an_engine_after_a_tcp_engine_keeps_its_own_transport(engines):
    writer(1024, protocol="tcp", clock=Clock())
    writer(1024, clock=Clock())
    assert [e.init_args[2] for e in engines] == ["tcp", "rdma"]
    assert [e.forced_tcp for e in engines] == ["true", None]


def test_read_returns_none_when_p_reads_another_dtype(engines):
    pool = writer(1024, clock=Clock())
    reader = ec.MooncakeEcReader(1024, "cpu")
    params = pool.put(11, rows(1))
    assert params["dtype"] == "bfloat16"
    assert reader.get(params, 11, torch.float16) is None


def test_put_into_free_space_syncs_once(engines, monkeypatch):
    pool = writer(1024, clock=Clock())
    syncs = []
    monkeypatch.setattr(ec, "_sync", syncs.append)
    pool.put(11, rows(1))
    assert len(syncs) == 1


def test_matched_rails_warn_that_reads_take_no_rail(engines, monkeypatch, caplog):
    monkeypatch.setenv("ATOM_MOONCAKE_MATCHED_RAILS", "rocep139s0,rocep140s0")
    with caplog.at_level("WARNING", logger="atom"):
        writer(1024, clock=Clock())
    assert "ATOM_MOONCAKE_MATCHED_RAILS" in caplog.text


def test_handle_names_its_transport_and_keeps_mooncake_fields_apart(engines):
    pool = writer(1024, clock=Clock())
    handle = pool.put(11, rows(1))
    assert {k: v for k, v in handle.items() if k != "mooncake"} == {
        "transport": "mooncake",
        "key": 11,
        "rows": 4,
        "dtype": "bfloat16",
    }
    assert set(handle["mooncake"]) == {
        "session",
        "address",
        "length",
        "generation",
        "slot",
    }


def test_read_refuses_generation_zero(engines):
    # A given-up slot is all zero: a handle claiming generation 0 must not
    # read it as a match.
    pool = writer(1024, clock=Clock())
    reader = ec.MooncakeEcReader(1024, "cpu")
    handle = pool.put(11, rows(1))
    pool._slots[0].zero_()
    assert reader.get(with_mooncake(handle, generation=0), 11, torch.bfloat16) is None


@pytest.mark.parametrize(
    "broken",
    [
        None,
        "not a dict",
        {},
        {"transport": "other"},
        {"rows": "4"},
        {"rows": 0},
        {"mooncake": None},
        {"mooncake": {}},
        {"mooncake": {"length": -256}},
        {"mooncake": {"length": 250}},
        {"mooncake": {"address": "0x10"}},
        {"mooncake": {"session": 7}},
        {"mooncake": {"slot": 0}},
    ],
)
def test_malformed_handle_reads_none_without_raising(engines, broken):
    pool = writer(1024, clock=Clock())
    reader = ec.MooncakeEcReader(1024, "cpu")
    handle = pool.put(11, rows(1))
    if isinstance(broken, dict) and "mooncake" in broken and broken["mooncake"]:
        bad = with_mooncake(handle, **broken["mooncake"])
    elif isinstance(broken, dict):
        bad = {k: v for k, v in {**handle, **broken}.items() if broken or k != "key"}
    else:
        bad = broken
    assert reader.get(bad, 11, torch.bfloat16) is None
    assert torch.equal(reader.get(handle, 11, torch.bfloat16), rows(1))


def test_factory_builds_mooncake_and_refuses_unknown_transports(engines):
    writer = create_writer("mooncake", 1024, "cpu")
    reader = create_reader("mooncake", 1024, "cpu")
    handle = writer.put(11, rows(1))
    assert torch.equal(reader.get(handle, 11, torch.bfloat16), rows(1))
    with pytest.raises(ValueError, match="unknown image embedding transport"):
        create_reader("nixl", 1024, "cpu")
    with pytest.raises(ValueError, match="unknown image embedding transport"):
        create_writer("nixl", 1024, "cpu")


def test_reader_without_mooncake_raises_on_construction(engines, monkeypatch):
    monkeypatch.setattr(ec, "MOONCAKE_AVAILABLE", False)
    with pytest.raises(RuntimeError, match="Mooncake is not installed"):
        create_reader("mooncake", 1024, "cpu")


def test_reader_takes_the_kv_connectors_hca_options(engines, monkeypatch):
    ec.MooncakeEcReader(1024, "cpu", kv_transfer_config={"ib_device": "rocep140s0"})
    assert engines[-1].init_args[3] == "rocep140s0"

    opened = []
    monkeypatch.setattr(
        ec, "_open_engine", lambda *a, **kw: opened.append((a, kw)) or (engines[-1], "")
    )
    kv = {"ib_device": "", "ib_enable_alternate_hca": True, "ib_hca_count": 3}
    ec.MooncakeEcReader(1024, "cpu", kv_transfer_config=kv)
    assert opened[0][0][2] == ""
    assert opened[0][1] == {"enable_alternate_hca": True, "hca_count": 3}


def test_engine_registers_on_alternate_hcas(engines, monkeypatch):
    monkeypatch.delenv("ATOM_MOONCAKE_IB_DEVICE")
    monkeypatch.setattr(ec, "gpu_pci_bdf", {1: "0000:05:00.0"}.__getitem__)
    monkeypatch.setattr(
        mooncake_hca, "auto_select_ib_device", {"0000:05:00.0": "ionic_1"}.__getitem__
    )
    monkeypatch.setattr(mooncake_hca, "numbered_ib_device", lambda i: f"ionic_{i}")
    monkeypatch.setattr(mooncake_hca, "ib_device_exists", lambda _: True)
    ec._open_engine(
        torch.device("cuda", 1), "rdma", enable_alternate_hca=True, hca_count=3
    )
    assert engines[-1].init_args[3] == "ionic_1,ionic_0,ionic_2"


def test_slot_holds_generation_address_length_and_a_zero_ack(engines):
    pool = writer(1024, slots=4, clock=Clock())
    handle = pool.put(11, rows(1))
    where = handle["mooncake"]
    slot = (where["slot"] - pool._region.data_ptr()) // 32
    assert pool._slots[slot].tolist() == [
        where["generation"],
        where["address"],
        where["length"],
        0,
    ]
    # Rows never overlap the slot table.
    assert where["address"] >= pool._region.data_ptr() + 4 * 32


def test_rows_equal_to_an_old_generation_never_revive_its_handle(engines):
    # The old layout kept the word in front of the rows, where a later
    # entry's rows could land and, by chance, equal it.
    clock = Clock()
    pool = writer(256, clock=clock)
    reader = ec.MooncakeEcReader(1024, "cpu")
    old = pool.put(11, rows(1))
    clock.now += LEASE_S
    forged = torch.full((32,), old["mooncake"]["generation"], dtype=torch.int64)
    pool.put(12, forged.view(torch.bfloat16).view(4, -1))
    assert reader.get(old, 11, torch.bfloat16) is None


def test_running_out_of_slots_evicts_only_past_the_lease(engines):
    clock = Clock()
    pool = writer(4096, slots=2, clock=clock)
    reader = ec.MooncakeEcReader(1024, "cpu")
    first = pool.put(1, rows(1))
    second = pool.put(2, rows(2))
    with pytest.raises(EcStoreFull, match="2 slots"):
        pool.put(3, rows(3))
    assert torch.equal(reader.get(first, 1, torch.bfloat16), rows(1))

    clock.now += LEASE_S
    third = pool.put(3, rows(3))
    assert third["mooncake"]["slot"] == first["mooncake"]["slot"]
    assert reader.get(first, 1, torch.bfloat16) is None
    assert torch.equal(reader.get(second, 2, torch.bfloat16), rows(2))
    assert torch.equal(reader.get(third, 3, torch.bfloat16), rows(3))


def test_reader_syncs_its_buffer_before_the_nic_writes_it(engines, monkeypatch):
    pool = writer(1024, clock=Clock())
    reader = ec.MooncakeEcReader(1024, "cpu")
    handle = pool.put(11, rows(1))
    events = []
    monkeypatch.setattr(
        ec, "_sync", lambda buf: events.append("sync" if buf is reader._buf else "e")
    )
    engine = reader._engine
    read = engine.transfer_sync_read
    monkeypatch.setattr(
        engine,
        "transfer_sync_read",
        lambda *a: events.append("read") or read(*a),
    )
    assert torch.equal(reader.get(handle, 11, torch.bfloat16), rows(1))
    assert events == ["sync", "read", "read"]


def test_every_fallback_is_logged_and_counted_by_reason(engines, caplog):
    clock = Clock()
    pool = writer(256, clock=clock)
    reader = ec.MooncakeEcReader(1024, "cpu")
    old = pool.put(11, rows(1))
    clock.now += LEASE_S
    pool.put(12, rows(2))
    with caplog.at_level("WARNING", logger="atom"):
        assert reader.get(old, 11, torch.bfloat16) is None
        assert reader.get(old, 99, torch.bfloat16) is None
        assert reader.get(old, 11, torch.float16) is None
    assert reader.fallbacks == {
        "entry given up or reused": 1,
        "key differs from this request's": 1,
        "stored as 'bfloat16', read as 'float16'": 1,
    }
    assert "entry given up or reused" in caplog.text
    assert "192.0.2.7:17000" in caplog.text


def test_slots_follow_the_region_size():
    # 1 GiB: 16384 slots, a 512 KiB table. Past a 60 s lease that is ~273
    # puts/s before slots, not space, could refuse one.
    assert ec.default_slots(1 << 30) == 16384
    assert ec.slot_table_bytes(16384) == 512 << 10
    assert ec.default_slots(1 << 20) == 16 and ec.default_slots(1000) == 1


def test_whole_region_is_registered_with_derived_slots(engines):
    pool = ec.MooncakeEcWriter(1 << 24, "cpu", clock=Clock())
    assert len(pool._slots) == 256
    # Exactly the region E sized (whole GiB in production), table included.
    assert engines[0].regions == [(pool._region.data_ptr(), 1 << 24)]
    assert pool._buf.numel() == (1 << 24) - ec.slot_table_bytes(256)


@pytest.mark.parametrize("entry_rows", [64, 512])  # 256 KiB, 2 MiB of bf16
def test_space_runs_out_before_slots_at_image_sized_entries(engines, entry_rows):
    pool = ec.MooncakeEcWriter(1 << 24, "cpu", clock=Clock())
    stored = 0
    with pytest.raises(EcStoreFull, match="inside its"):
        while True:
            pool.put(stored, torch.zeros(entry_rows, 2048, dtype=torch.bfloat16))
            stored += 1
    # The pool filled up with slots to spare.
    assert stored == pool._buf.numel() // (entry_rows * 2048 * 2)
    assert len(pool._free_slots) > 0


def test_a_region_too_small_for_its_slots_is_refused(engines):
    with pytest.raises(ValueError, match="leaves no pool"):
        ec.MooncakeEcWriter(64, "cpu", slots=2)


def test_ec_transfer_imports_nothing_from_kv_transfer():
    import subprocess
    import sys

    code = (
        "import sys, atom.ec_transfer.mooncake, atom.utils.mooncake_hca; "
        "print(sorted(m for m in sys.modules if m.startswith('atom.kv_transfer')))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]"
