# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU tests of the Mooncake Store offload of an engine that runs the SWA window pool (`mooncake_store/swa_window.py`).

The scheduler's half (windows pinned for a save and indexed once every rank reported, hits capped at the boundaries whose window the Store
holds, pages reserved for a load) driven over the real `BlockManager` against the fake device of `test_swa_window_pool_scheduler.py`, and
the worker's half (the split of the KV tensors, the objects of a window, a put and a get through a fake client and fake slots) over a codec
that moves numpy pages.
"""

import contextlib
import hashlib
import threading
import time
from collections import Counter
from types import SimpleNamespace

import pytest
import torch
from conftest import MockConfig
from test_swa_window_pool_scheduler import BS, Device, W, decode, make_bm, prefill

from atom.config import KVCacheTensor
from atom.kv_transfer.disaggregation.types import ConnectorCompletion, SaveOperationId
from atom.kv_transfer.offload.dense.kv_byte_codec import DenseKVByteCodec
from atom.kv_transfer.offload.kv_store.keys import DIGEST_BYTES
from atom.kv_transfer.offload.mooncake_store import swa_window
from atom.kv_transfer.offload.mooncake_store.keys import chunk_group_id
from atom.kv_transfer.offload.mooncake_store.swa_window import (
    WINDOW_LOAD_CHANNEL,
    WINDOW_SAVE_CHANNEL,
    MooncakeStoreWindowConnector,
    MooncakeStoreWindowScheduler,
    WindowLoadSpec,
    WindowSaveSpec,
    window_group,
    window_keys,
    window_objects,
)
from atom.model_engine.swa_window_pool import (
    SWA_POOL_CLASS,
    SwaPoolExhausted,
    SwaWindowManager,
)

STORE = {
    "kv_connector": "mooncake_store",
    "kv_role": "offload",
    "kv_connector_extra_config": {
        "mooncake_store.master": "127.0.0.1:50051",
        "mooncake_store.metadata": "http://127.0.0.1:8080/metadata",
        "mooncake_store.chunk_tokens": 16,
    },
}

CHUNK = 16  # tokens: 4 blocks of the fake device
HOLD_SLOTS = 16  # windows a save may have pinned at once


def test_the_scheduler_turns_the_window_on_when_the_block_manager_has_a_pool():
    for bm, want in ((_bm(), True), (SimpleNamespace(swa=None), False)):
        s = MooncakeStoreWindowScheduler.__new__(MooncakeStoreWindowScheduler)
        s._block_manager, s._hit_cap_hook, s._window_on = None, None, False
        s.chunk_size = CHUNK
        s.bind_block_manager(bm)
        assert s._window_on is want
        assert (s._hit_cap_hook == s._window_hit_cap) is want


def test_a_pool_built_without_hold_slots_is_reported_loudly(caplog):
    """`hold_window` takes no hold with no slots, so no window would ever be saved: the scheduler says so when it binds, not by counters only."""

    def fresh():
        s = MooncakeStoreWindowScheduler.__new__(MooncakeStoreWindowScheduler)
        s._block_manager, s._hit_cap_hook, s._window_on = None, None, False
        s.chunk_size = CHUNK
        return s

    with caplog.at_level("WARNING", logger="atom"):
        fresh().bind_block_manager(SimpleNamespace(swa=SimpleNamespace(hold_slots=0)))
    assert "without hold slots" in caplog.text
    caplog.clear()
    with caplog.at_level("WARNING", logger="atom"):
        fresh().bind_block_manager(_bm())
    assert "without hold slots" not in caplog.text


# ------------------------------------------------------------------------------------------------------------------------ keys and objects
def test_keys_groups_and_objects():
    d = b"\xab" * DIGEST_BYTES
    keys = window_keys("ns", 2, 4, d, 3)
    assert keys == [f"ns/w2of4/swa-{'ab' * 16}/{i:02d}" for i in range(3)]
    # the window is in the group of the chunk at its boundary: they are evicted, and kept by a lookup, together
    assert window_group("ns", d) == chunk_group_id("ns", d) == f"ns/group/{'ab' * 16}"
    assert window_objects([5, 6, 7, 8, 9], 2) == [[5, 6], [7, 8], [9]]
    assert window_objects([5, 6], 8) == [[5, 6]]
    # no window key is a chunk key (`ns/w2of4/<digest>`)
    assert not any(k.rsplit("/", 1)[-1] == d.hex() for k in keys)


# ------------------------------------------------------------------------------------------------------------------------ the scheduler
class Seq:
    """What the scheduler reads of a request; its chunk digests are the sequence's own (`prompt_chunk_hashes` keeps them)."""

    def __init__(self, sid, prompt, table):
        self.id = sid
        self.num_prompt_tokens = self.num_cached_tokens = len(prompt)
        self.block_table = table
        chunks = len(prompt) // CHUNK
        self._kv_store_chunk_hashes = b"".join(
            hashlib.blake2b(
                repr(prompt[: (i + 1) * CHUNK]).encode(), digest_size=DIGEST_BYTES
            ).digest()
            for i in range(chunks)
        )


def _scheduler(bm):
    s = MooncakeStoreWindowScheduler.__new__(MooncakeStoreWindowScheduler)
    s.chunk_size = CHUNK
    s.virtual_block_size = BS
    s._window_on = True
    s._windows = __import__("collections").OrderedDict()
    s._window_pending, s._window_inflight, s._window_load_digest = {}, set(), {}
    s._window_load_done = __import__("collections").OrderedDict()
    s._window_prehold, s._save_tracker, s._do_save = {}, {}, True
    s._window_pin_ttl_s = 310.0
    s._next_window_log_at = time.monotonic() + 1e9
    s.window_stats = Counter()
    s._block_manager = bm
    return s


def _digests(seq):
    h = seq._kv_store_chunk_hashes
    return [h[i : i + DIGEST_BYTES] for i in range(0, len(h), DIGEST_BYTES)]


def _bm():
    bm = make_bm()
    bm.swa = SwaWindowManager(
        64, W, BS, tail_slack=CHUNK // BS - 1, hold_slots=HOLD_SLOTS
    )
    return bm


def test_a_hit_is_capped_at_the_rightmost_boundary_whose_window_is_stored():
    s = _scheduler(_bm())
    seq = Seq(1, list(range(40 * CHUNK + 10)), [])
    d = _digests(seq)
    assert (
        s._window_hit_cap(seq, 40 * CHUNK) == 0
    )  # nothing stored: a host hit cannot be resumed from
    s._windows[d[9]] = None  # a window at 10 chunks
    s._windows[d[29]] = None  # and at 30
    assert s._window_hit_cap(seq, 40 * CHUNK) == 30 * CHUNK
    assert s._window_hit_cap(seq, 30 * CHUNK) == 30 * CHUNK
    assert s._window_hit_cap(seq, 29 * CHUNK) == 10 * CHUNK
    assert s._window_hit_cap(seq, 9 * CHUNK) == 0
    assert s.window_stats["hit_capped"] == 3 and s.window_stats["hit_dropped"] == 2


def _emit(s, seq, bm, dev_op):
    block_ids = list(seq.block_table)
    aligned = (seq.num_prompt_tokens // CHUNK) * CHUNK
    return s._build_save_request(seq, 0, aligned, dev_op, block_ids, True)


def test_a_save_that_reaches_the_prompts_last_chunk_carries_the_window(seq_factory):
    bm = _bm()
    dev = Device()
    prompt = list(range(1000, 1050))
    real = seq_factory(list(prompt), block_size=BS)
    prefill(bm, dev, real, chunk=7)
    s = _scheduler(bm)
    seq = Seq(5, prompt, list(real.block_table))
    op = SaveOperationId(5, 0)
    req = _emit(s, seq, bm, op)
    spec = req.window_save
    assert spec.boundary_tokens == 48 and spec.digest == _digests(seq)[-1]
    assert len(spec.pages) == bm.swa.back_blocks and all(p > 0 for p in spec.pages)
    assert ("window", "5") in bm.swa._holds and s._window_pending[op][0] == spec.digest
    # an earlier chunk's save does not carry it, and nor does a second save of the same prompt end while the first is in flight
    earlier = s._build_save_request(
        seq, 0, 32, SaveOperationId(5, 1), list(seq.block_table), False
    )
    assert getattr(earlier, "window_save", None) is None
    again = _emit(s, seq, bm, SaveOperationId(5, 2))
    assert getattr(again, "window_save", None) is None
    assert s.window_stats["save_skipped_inflight"] == 1
    # once it is reported, the same prompt end carries a window again: a save that reaches it has just computed the chunk
    s.connector_completion(ConnectorCompletion(WINDOW_SAVE_CHANNEL, op, True))
    after = _emit(s, seq, bm, SaveOperationId(5, 3))
    assert after.window_save.digest == spec.digest


def _exhaust(manager):
    """Every page the pool will give: what the next requests would take."""
    taken = set()
    try:
        while True:
            taken.add(manager._take_page())
    except SwaPoolExhausted:
        return taken


def test_a_request_that_finishes_before_its_last_save_is_emitted_keeps_its_window(
    seq_factory, monkeypatch
):
    """The Store writes slower than prefill computes, so a save can come after its request has left: it reads the chunks' blocks back, and the pool
    has given the retained window to whoever needed the pages. A request that finishes with the save of its prompt's last chunk still to come
    pins that window while it still holds its pages."""
    from atom.kv_transfer.offload.chunked_scheduler import ChunkedOffloadSchedulerBase

    monkeypatch.setattr(
        ChunkedOffloadSchedulerBase, "request_finished", lambda self, seq: None
    )

    def run(pin):
        bm = _bm()
        dev = Device()
        prompt = list(range(1000, 1050))
        real = seq_factory(list(prompt), block_size=BS)
        prefill(bm, dev, real, chunk=7)
        s = _scheduler(bm)
        seq = Seq(real.id, prompt, list(real.block_table))
        s._save_tracker[str(seq.id)] = [
            seq,
            0,
        ]  # nothing of the prompt has been saved yet
        if pin:
            s.request_finished(seq)
        table = list(real.block_table)
        bm.deallocate(real)
        _exhaust(bm.swa)  # other requests take every page they can
        seq.block_table = []
        return s, bm, seq, table

    s, bm, seq, table = run(pin=True)
    assert s.window_stats["prehold"] == 1 and str(seq.id) in s._window_prehold
    req = s._build_save_request(seq, 0, 48, SaveOperationId(seq.id, 0), table, True)
    assert len(req.window_save.pages) == bm.swa.back_blocks
    assert s.window_stats["saves"] == 1 and not s._window_prehold
    s.connector_completion(
        ConnectorCompletion(WINDOW_SAVE_CHANNEL, SaveOperationId(seq.id, 0), True)
    )
    assert not bm.swa._holds and _digests(seq)[-1] in s._windows

    s, bm, seq, table = run(pin=False)  # without the pin the window is gone
    req = s._build_save_request(seq, 0, 48, SaveOperationId(seq.id, 0), table, True)
    assert getattr(req, "window_save", None) is None
    assert s.window_stats["save_skipped_no_window"] == 1


def test_a_window_pinned_for_a_save_that_never_comes_is_let_go(
    seq_factory, monkeypatch
):
    from atom.kv_transfer.offload.chunked_scheduler import ChunkedOffloadSchedulerBase
    from atom.kv_transfer.offload.kv_store.scheduler import KVStoreOffloadScheduler

    monkeypatch.setattr(
        ChunkedOffloadSchedulerBase, "request_finished", lambda self, seq: None
    )
    monkeypatch.setattr(
        KVStoreOffloadScheduler, "build_connector_meta", lambda self: "meta"
    )
    bm = _bm()
    dev = Device()
    prompt = list(range(1000, 1050))
    real = seq_factory(list(prompt), block_size=BS)
    prefill(bm, dev, real, chunk=7)
    s = _scheduler(bm)
    seq = Seq(real.id, prompt, list(real.block_table))
    s._save_tracker[str(seq.id)] = [seq, 0]
    s.request_finished(seq)
    assert bm.swa._holds and s._window_prehold
    # the save is retired without ever being emitted (its blocks were recycled): the pin goes with it
    del s._save_tracker[str(seq.id)]
    assert s.build_connector_meta() == "meta"
    assert not bm.swa._holds and not s._window_prehold
    # a request whose prompt end was not computed, or whose save has been emitted, pins nothing
    s._save_tracker[str(seq.id)] = [seq, 48]
    s.request_finished(seq)
    short = Seq(seq.id, prompt, list(real.block_table))
    short.num_cached_tokens = 20
    s._save_tracker[str(seq.id)] = [short, 0]
    s.request_finished(short)
    assert not bm.swa._holds and s.window_stats["prehold"] == 1


def test_every_ranks_report_releases_the_pin_and_indexes_the_window(seq_factory):
    bm = _bm()
    dev = Device()
    prompt = list(range(1000, 1050))
    real = seq_factory(list(prompt), block_size=BS)
    prefill(bm, dev, real, chunk=7)
    s = _scheduler(bm)
    seq = Seq(5, prompt, list(real.block_table))
    ok, bad = SaveOperationId(5, 0), SaveOperationId(5, 1)
    _emit(s, seq, bm, ok)
    assert (
        s.connector_completion(ConnectorCompletion(WINDOW_SAVE_CHANNEL, ok, True))
        is None
    )
    digest = _digests(seq)[-1]
    assert (
        digest in s._windows and digest not in s._window_inflight and not bm.swa._holds
    )
    # a failed window pins nothing and is not indexed
    other = Seq(6, list(range(2000, 2050)), list(real.block_table))
    _emit(s, other, bm, bad)
    assert (
        s.connector_completion(ConnectorCompletion(WINDOW_SAVE_CHANNEL, bad, False))
        is None
    )
    assert _digests(other)[-1] not in s._windows and not bm.swa._holds
    # a report of a pin that already expired is ignored, and other channels still reach the base class
    assert (
        s.connector_completion(
            ConnectorCompletion(WINDOW_SAVE_CHANNEL, SaveOperationId(9, 9), True)
        )
        is None
    )
    assert len(s._windows) == 1
    assert (
        s.connector_completion(ConnectorCompletion("not.a.channel", ok, True)) is False
    )


def test_a_pin_whose_save_never_reports_expires(seq_factory):
    bm = _bm()
    dev = Device()
    prompt = list(range(1000, 1050))
    real = seq_factory(list(prompt), block_size=BS)
    prefill(bm, dev, real, chunk=7)
    s = _scheduler(bm)
    seq = Seq(5, prompt, list(real.block_table))
    op = SaveOperationId(5, 0)
    _emit(s, seq, bm, op)
    token = ("window", "5")
    s._window_pending[op] = (s._window_pending[op][0], time.monotonic() - 400, token)
    bm.swa._holds[token] = (time.monotonic() - 400, bm.swa._holds[token][1])
    from atom.kv_transfer.offload.kv_store.scheduler import KVStoreOffloadScheduler

    KVStoreOffloadScheduler.build_connector_meta = (
        lambda self: "meta"
    )  # the base builds nothing here
    try:
        assert s.build_connector_meta() == "meta"
    finally:
        del KVStoreOffloadScheduler.build_connector_meta
    assert not s._window_pending and not s._window_inflight and not bm.swa._holds


def _host_round_trip(seq_factory, bm, s, hbm_wipe=True):
    """A prompt saved (chunks and window), the HBM wiped, the next turn's request loaded from the host; every read of the prefill that follows
    is checked against the token it should hold."""
    dev = Device()
    p1 = list(range(1000, 1050))
    s1 = seq_factory(list(p1), block_size=BS)
    prefill(bm, dev, s1, chunk=7)
    seq = Seq(5, p1, list(s1.block_table))
    req = _emit(s, seq, bm, SaveOperationId(5, 0))
    spec = req.window_save
    full = {i: list(dev.full[s1.block_table[i]]) for i in range(12)}
    window = [list(dev.page_mem[p]) for p in spec.pages]
    s.connector_completion(
        ConnectorCompletion(WINDOW_SAVE_CHANNEL, SaveOperationId(5, 0), True)
    )
    decode(bm, dev, s1, list(range(2000, 2012)))
    bm.deallocate(s1)
    if hbm_wipe:
        bm.clear_cache()
    return p1, full, window


def _load_request(s, seq, boundary):
    from atom.kv_transfer.disaggregation.types import LoadOperationId
    from atom.kv_transfer.offload.metadata import LoadSpec

    spec = LoadSpec(hbm_cached_tokens=0, lmcache_cached_tokens=boundary, can_load=True)
    return s._build_load_request(seq, spec, LoadOperationId(seq.id, 0), boundary)


def test_the_window_reaches_a_later_request_through_the_scheduler_hooks(seq_factory):
    bm = _bm()
    s = _scheduler(bm)
    p1, full, window = _host_round_trip(seq_factory, bm, s)
    dev2 = Device()
    p2 = p1 + list(range(3000, 3022))
    s2 = seq_factory(list(p2), block_size=BS)
    seq = Seq(s2.id, p2, [])
    assert (
        s._window_hit_cap(seq, 48) == 48
    )  # the hit the Store reports, capped where the window is
    n = bm.can_allocate(s2)
    assert n == 0, "everything was evicted: no HBM hit"
    bm.allocate(s2, n)
    seq.block_table = list(s2.block_table)
    load = _load_request(s, seq, 48).window_load
    assert (
        load.digest == _digests(seq)[2]
        and len(load.pages) == bm.swa.back_blocks
        and all(load.pages)
    )
    assert s._window_load_digest[str(s2.id)] == load.digest
    # the worker's unpack: the chunks into the request's blocks, the window into the reserved pages
    for i in range(12):
        dev2.full[s2.block_table[i]] = list(full[i])
    for page, content in zip(load.pages, window, strict=True):
        dev2.page_mem[page] = list(content)
    s2.num_cached_tokens = 48
    bm.hash_blocks(s2, 48, start_tokens=0)
    start = 48
    while start < s2.num_prompt_tokens:
        end = min(s2.num_prompt_tokens, start + 7)
        dev2.apply(bm.swa_prepare([(s2, start, end, end)]))
        dev2.forward(
            s2, start, end
        )  # asserts that every window read returns the right token
        bm.hash_blocks(s2, end - start, start_tokens=start)
        start = end
    assert dev2.reads > 0
    bm.deallocate(s2)
    assert bm.swa.num_pinned == 0


def test_a_load_without_a_window_or_pages_fails_on_the_worker_and_only_a_window_gone_report_forgets_the_window(
    seq_factory, monkeypatch
):
    from atom.kv_transfer.offload.chunked_scheduler import ChunkedOffloadSchedulerBase

    bm = _bm()
    s = _scheduler(bm)
    p1, _, _ = _host_round_trip(seq_factory, bm, s)
    s2 = seq_factory(p1 + list(range(3000, 3022)), block_size=BS)
    bm.allocate(s2, bm.can_allocate(s2))
    seq = Seq(s2.id, list(s2.token_ids), list(s2.block_table))
    digest = _digests(seq)[2]
    # the window was forgotten between the hit and the dispatch: the load carries no pages, the worker fails it, the request prefills
    s._windows.clear()
    assert _load_request(s, seq, 48).window_load == WindowLoadSpec(digest, 48, ())
    assert s.window_stats["load_no_window"] == 1
    # a pool with no page to give
    s._windows[digest] = None

    def exhausted(*args):
        raise SwaPoolExhausted("full")

    monkeypatch.setattr(bm.swa, "reserve_for_load", exhausted)
    assert _load_request(s, seq, 48).window_load.pages == ()
    assert s.window_stats["load_no_pages"] == 1
    # a load that failed leaves the index alone (the chunks, the pages or the Store's refusal may be why); so does one that finished
    monkeypatch.setattr(
        ChunkedOffloadSchedulerBase, "load_failed", lambda self, r: True
    )
    monkeypatch.setattr(
        ChunkedOffloadSchedulerBase, "load_finished", lambda self, r: True
    )
    other = b"\x09" * DIGEST_BYTES
    s._windows[other] = None
    s._window_load_digest["9"] = other
    s._windows[digest] = None
    s._window_load_digest[str(s2.id)] = digest
    assert s.load_failed(s2.id) is True
    assert digest in s._windows and other in s._windows
    assert s.window_stats["window_forgotten"] == 0
    assert s.load_finished(9) is True and not s._window_load_digest
    # a load whose window was restored, or that failed for another reason, reports success on the window channel: nothing changes
    fine = ConnectorCompletion(WINDOW_LOAD_CHANNEL, s2.id, True)
    assert s.connector_completion(fine) is None
    assert digest in s._windows and s.window_stats["window_forgotten"] == 0
    # the ranks' combined report says a get found the window's objects gone: the index forgets exactly that window, once, whether the report
    # comes before the load's terminal or after it
    gone = ConnectorCompletion(WINDOW_LOAD_CHANNEL, s2.id, False)
    assert s.connector_completion(gone) is None  # after load_failed
    assert digest not in s._windows and other in s._windows
    assert s.window_stats["window_forgotten"] == 1
    assert s.connector_completion(gone) is None  # a repeat finds nothing to forget
    assert s.window_stats["window_forgotten"] == 1
    s._windows[digest] = None
    s._window_load_digest[str(s2.id)] = digest
    assert s.connector_completion(gone) is None  # before the terminal
    assert digest not in s._windows and s.window_stats["window_forgotten"] == 2
    # a report for a request the scheduler does not know changes nothing
    s._windows[digest] = None
    unknown = ConnectorCompletion(WINDOW_LOAD_CHANNEL, 12345, False)
    assert s.connector_completion(unknown) is None
    assert digest in s._windows


def test_the_lowered_hit_of_the_store_keeps_the_window_of_the_chunk_floor(seq_factory):
    """The Store loads whole chunks, so an HBM hit that ends inside a chunk is lowered to the chunk floor (here 4 blocks): the pool keeps
    `tail_slack` blocks behind a prompt's end for that, and the block manager checks the window of the floor.
    """
    from atom.model_engine.block_manager import AdmissionProbe

    bm, dev = _bm(), Device()
    p1 = list(range(1000, 1046))  # 11 full blocks; the floor of a 4-block chunk is 8
    s1 = seq_factory(list(p1), block_size=BS)
    prefill(bm, dev, s1, chunk=46)
    decode(bm, dev, s1, list(range(2000, 2008)))
    bm.deallocate(s1)
    s2 = seq_factory(p1 + list(range(3000, 3060)), block_size=BS)
    probe = AdmissionProbe()
    probe.num_cached_blocks = bm.can_allocate(s2, record=False, probe=probe)
    bm._min_load_tokens = 0
    assert probe.num_cached_blocks == 11
    assert (
        bm.lower_hit_to_chunk(s2, probe, CHUNK, tier_hit=96)
        and probe.num_cached_blocks == 8
    )


# ------------------------------------------------------------------------------------------------------------------------ the worker
PAGE = 8  # bytes of one window page in the fake codec


def _tensor(blocks, name):
    t = KVCacheTensor(layer_num=int(name.rsplit("_", 1)[-1]))
    t.k_cache = torch.zeros(blocks, 2, 4, dtype=torch.uint8)
    t.v_cache = torch.zeros(blocks, 2, 4, dtype=torch.uint8)
    return t


def test_the_kv_tensors_split_into_the_two_pools_by_the_layers_flag(monkeypatch):
    w = MooncakeStoreWindowConnector.__new__(MooncakeStoreWindowConnector)
    w._config = MockConfig(
        kv_transfer_config=dict(STORE), pool_entries={SWA_POOL_CLASS: 9}
    )
    caches = {
        f"layer_{i}": _tensor(9 if i % 2 == 0 else 20, f"layer_{i}") for i in range(6)
    }
    for i in range(6):
        caches[f"layer_{i}"].window_pool = i % 2 == 0
    got = {}

    def full_codec(self, kv_caches, transfer_tensors, num_blocks):
        got["full"] = (sorted(kv_caches), num_blocks)
        return "full codec"

    monkeypatch.setattr(
        "atom.kv_transfer.offload.mooncake_store.worker.MooncakeStoreOffloadConnector._build_codec",
        full_codec,
    )
    assert w._build_codec(caches, None, 20) == "full codec"
    assert got["full"] == (["layer_1", "layer_3", "layer_5"], 20)
    assert isinstance(w._window_codec, DenseKVByteCodec)
    assert (
        w._window_codec.num_blocks == 9 and w._window_codec.bytes_per_block == 3 * 2 * 8
    )
    # an engine that runs one pool (no layer in a window pool) is moved as the plain connector moves it
    w2 = MooncakeStoreWindowConnector.__new__(MooncakeStoreWindowConnector)
    w2._config = MockConfig(kv_transfer_config=dict(STORE))
    for kvt in caches.values():
        kvt.window_pool = False
    got.clear()
    assert w2._build_codec(caches, None, 20) == "full codec"
    assert len(got["full"][0]) == 6 and w2.__dict__.get("_window_codec") is None
    # a pool that is not one (no full layer, too few pages) is a startup error, not a silent single pool
    for flags, pages in (((True,) * 6, 9), ((True, False) * 3, 4)):
        for i, flag in enumerate(flags):
            caches[f"layer_{i}"].window_pool = flag
        w._config = MockConfig(pool_entries={SWA_POOL_CLASS: pages})
        with pytest.raises(RuntimeError, match="do not split into the two pools"):
            w._build_codec(caches, None, 20)


def test_the_scratch_block_may_repeat_in_an_unpack_and_nothing_else_may():
    codec = DenseKVByteCodec({"layer_0": _tensor(9, "layer_0")}, num_blocks=9)
    groups = [[3, 0, 0], [0, 5]]
    _, flat, counts = codec._normalize_block_id_groups(
        groups, reject_repeated=True, scratch_block=0
    )
    assert flat == [3, 0, 0, 0, 5] and counts == [3, 2]
    with pytest.raises(ValueError, match="duplicate"):
        codec._normalize_block_id_groups(groups, reject_repeated=True)
    with pytest.raises(ValueError, match="duplicate"):
        codec._normalize_block_id_groups(
            [[3, 4, 3]], reject_repeated=True, scratch_block=0
        )


class _PageCodec:
    """A window codec over numpy-like pages: an object is its pages one after another."""

    device = torch.device("cpu")
    bytes_per_block = PAGE
    num_blocks = 64

    def __init__(self, mem):
        self.mem = mem  # page -> bytes
        self.scratch = set()

    def prepare_block_id_groups(self, groups, *, device, stream, scratch_block=None):
        return groups[0], scratch_block

    def gpu_to_chunk_major_device_buffer_prepared(self, buf, owner, index, *, stream):
        offset = 0
        for obj in owner[0]:
            for page in obj:
                buf[offset : offset + PAGE] = self.mem[page]
                offset += PAGE

    def chunk_major_device_buffer_to_gpu_prepared(self, buf, owner, index, *, stream):
        offset = 0
        for obj in owner[0]:
            for page in obj:
                self.mem[page] = buf[offset : offset + PAGE].clone()
                offset += PAGE
        self.scratch.add(owner[1])


class _Pool:
    device = torch.device("cpu")

    def __init__(self, slot_bytes):
        self.slot_bytes, self.released, self.quarantined = slot_bytes, 0, []

    def window(self, region, workers):
        return 2

    def release(self, slots):
        self.released += len(slots)

    def quarantine(self, slots, reason=""):
        self.quarantined += list(slots)


class _Client:
    master_server_addr = "fake"

    def __init__(self):
        self.objects, self.puts = {}, []


def _worker(monkeypatch, mem, pages_per_object=2):
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(
        swa_window.atom_lmcache_staging, "fence_submitted_work", lambda stream: None
    )
    w = MooncakeStoreWindowConnector.__new__(MooncakeStoreWindowConnector)
    w._window_codec = _PageCodec(mem)
    w._window_pages_per_object = pages_per_object
    w._namespace, w._rank, w._world = "ns", 1, 4
    w.save_workers = w.load_workers = 1
    w._lock = threading.Lock()
    w._connector_completions = set()
    w._window_stats = Counter()
    w._next_window_log_at = time.monotonic() + 1e9
    w._store_distrusted = None
    pool, client = _Pool(pages_per_object * PAGE), _Client()
    slots = []

    def acquire(region, n):
        slots[:] = [
            SimpleNamespace(
                tensor=torch.zeros(pool.slot_bytes, dtype=torch.uint8), ptr=i
            )
            for i in range(n)
        ]
        return list(slots)

    def put(keys, ptrs, sizes, group_ids=None):
        # the fake Store keeps what the slots hold at the put
        for key, slot, size in zip(keys, slots, sizes, strict=True):
            client.objects[key] = bytes(slot.tensor[:size].tolist())
        client.puts.append((list(keys), list(sizes), list(group_ids)))
        return [0] * len(keys)

    def get(keys, ptrs, sizes):
        out = []
        for key, slot in zip(keys, slots, strict=True):
            data = client.objects.get(key)
            if data is None:
                out.append(-704)
                continue
            slot.tensor[: len(data)] = torch.tensor(list(data), dtype=torch.uint8)
            out.append(len(data))
        return out

    pool.acquire, client.put, client.get = acquire, put, get
    w._registered = lambda: (pool, client, None)
    w._in_place_stream = lambda: SimpleNamespace(wait_event=lambda event: None)
    w._source_read_deadline = lambda req: req.deadline
    w._profile_enabled = lambda: False
    w._settle_put = lambda p, s, answer: (
        None if all(c == 0 for c in answer[0]) else "failed"
    )
    w._settle = lambda p, s, codes, secs: p.release(s)
    w._load_refusal = lambda c: getattr(w, "refusal", None)
    w._release_once_device_idle = lambda p, s: p.release(s)
    w._warn_rate_limited = lambda *args, **kw: None
    return w, pool, client


def _req(**spec):
    return SimpleNamespace(
        req_id=7, save_operation=SaveOperationId(7, 0), deadline=None, **spec
    )


def test_a_window_put_and_get_round_trip_through_the_objects(monkeypatch):
    import numpy as np

    rng = np.random.default_rng(0)
    src = {
        p: torch.tensor(rng.integers(0, 256, PAGE, dtype=np.uint8)) for p in range(40)
    }
    w, _pool, client = _worker(monkeypatch, dict(src))
    digest = b"\x11" * DIGEST_BYTES
    pages = (5, 6, 7, 8, 9)  # three objects of 2, 2 and 1 pages
    save = _req(window_save=WindowSaveSpec(digest, 48, pages))
    assert w._put_window(save, save.window_save, None) is True
    keys = window_keys("ns", 1, 4, digest, 3)
    assert [k for put in client.puts for k in put[0]] == keys
    assert [n for put in client.puts for n in put[1]] == [
        2 * PAGE,
        2 * PAGE,
        PAGE,
    ]  # the last object holds what is left, nothing is padded
    assert {g for put in client.puts for g in put[2]} == {window_group("ns", digest)}
    assert w._window_stats["put_bytes"] == 5 * PAGE
    # a later request: the window goes to other pages, two of them (blocks it already holds) skipped into the scratch page
    blank = torch.full((PAGE,), 0xAB, dtype=torch.uint8)
    dst = {p: blank.clone() for p in range(40)}
    w._window_codec.mem = dst
    new = (21, 0, 0, 30, 31)
    load = _req(window_load=WindowLoadSpec(digest, 48, new))
    assert w._get_window(load, load.window_load) is True
    for page, source in zip(new, pages, strict=True):
        if page:
            assert torch.equal(dst[page], src[source]), page
    assert all(torch.equal(dst[p], blank) for p in range(1, 40) if p not in new)
    assert w._window_codec.scratch == {0}
    # an object whose pages the request holds already is not read: object 0 is not in the Store now and is not asked for
    client.objects.pop(keys[0])
    held = _req(window_load=WindowLoadSpec(digest, 48, (0, 0, 21, 22, 23)))
    assert w._get_window(held, held.window_load) is True


def _gone(req):
    """Whether the last `_get_window` of `req` found the window's objects gone (what the worker reports with the load's terminal)."""
    gone = bool(getattr(req, "_window_gone", False))
    req._window_gone = False
    return gone


def test_a_window_that_cannot_be_restored_fails_the_load(monkeypatch):
    w, pool, client = _worker(
        monkeypatch, {p: torch.zeros(PAGE, dtype=torch.uint8) for p in range(40)}
    )
    digest = b"\x22" * DIGEST_BYTES
    key = window_keys("ns", 1, 4, digest, 1)[0]
    load = _req(window_load=WindowLoadSpec(digest, 48, (5, 6)))
    assert w._get_window(load, load.window_load) is False  # missing from the Store
    assert _gone(load)  # the window is gone: the scheduler is told to forget it
    assert pool.quarantined == []  # a failed get settles its slot, it does not leak it
    client.objects[key] = b"\x00" * (PAGE + 1)
    assert w._get_window(load, load.window_load) is False  # an object of another size
    assert _gone(load)
    empty = _req(window_load=WindowLoadSpec(digest, 48, ()))
    assert w._get_window(empty, empty.window_load) is False  # no pages were arranged
    assert not _gone(empty)
    client.objects[key] = b"\x00" * (2 * PAGE)
    assert w._get_window(load, load.window_load) is True
    w.refusal = "the Store carries the taint marker"
    assert (
        w._get_window(load, load.window_load) is False
    )  # the Store is not to be read from
    # the last two say nothing about the window (no pages were arranged; the Store refused the call)
    assert not _gone(load)


def test_every_load_that_carried_a_window_reports_it_from_every_rank(monkeypatch):
    """The TP aggregator completes a key only when every rank has reported it, so a rank reports on every load with a window: gone only when
    its own get found the objects missing, success for the rest (including a load whose chunks failed before the window was tried).
    """
    from atom.kv_transfer.offload.kv_store.worker import KVStoreOffloadConnector

    terminals = []
    monkeypatch.setattr(
        KVStoreOffloadConnector,
        "_report_load_terminal",
        lambda self, req, ok: terminals.append((req.req_id, ok)),
    )
    w, _pool, client = _worker(
        monkeypatch, {p: torch.zeros(PAGE, dtype=torch.uint8) for p in range(40)}
    )
    digest = b"\x44" * DIGEST_BYTES
    key = window_keys("ns", 1, 4, digest, 1)[0]

    def report(req, chunks_ok):
        w._connector_completions.clear()
        w._report_load_terminal(req, chunks_ok)
        (done,) = w._connector_completions
        assert done.channel == WINDOW_LOAD_CHANNEL and done.operation_id == req.req_id
        return done.succeeded

    gone = _req(window_load=WindowLoadSpec(digest, 48, (5, 6)))
    assert report(gone, True) is False  # the objects are missing
    assert terminals[-1] == (7, False)  # the load fails, and says so as before
    client.objects[key] = b"\x00" * (2 * PAGE)
    served = _req(window_load=WindowLoadSpec(digest, 48, (5, 6)))
    assert report(served, True) is True
    assert terminals[-1] == (7, True)
    chunks_failed = _req(window_load=WindowLoadSpec(digest, 48, (5, 6)))
    assert (
        report(chunks_failed, False) is True
    )  # the window was not tried: nothing is known against it
    assert terminals[-1] == (7, False)
    no_pages = _req(window_load=WindowLoadSpec(digest, 48, ()))
    assert report(no_pages, True) is True
    # a load that carries no window reports nothing on the window channel
    w._connector_completions.clear()
    w._report_load_terminal(_req(window_load=None), True)
    assert not w._connector_completions


def test_a_save_past_its_source_read_deadline_puts_nothing(monkeypatch):
    w, _pool, client = _worker(
        monkeypatch, {p: torch.zeros(PAGE, dtype=torch.uint8) for p in range(40)}
    )
    req = _req(window_save=WindowSaveSpec(b"\x33" * DIGEST_BYTES, 48, (5, 6, 7)))
    req.deadline = time.monotonic() - 1
    assert w._put_window(req, req.window_save, None) is False
    assert client.puts == [] and w._window_stats["past_deadline"] == 1


def _completions(w):
    return {(c.channel, c.operation_id, c.succeeded) for c in w._connector_completions}


def test_every_save_that_carried_a_window_reports_once(monkeypatch):
    w, _pool, _client = _worker(
        monkeypatch, {p: torch.zeros(PAGE, dtype=torch.uint8) for p in range(40)}
    )
    monkeypatch.setattr(
        "atom.kv_transfer.offload.dense.connector.DenseOffloadConnector._record_save_failure",
        lambda self, req, *, source_quiescent=False: None,
    )
    # a save that failed before its chunks ran (or gave up on them) still releases the window's pin
    req = _req(window_save=WindowSaveSpec(b"\x44" * DIGEST_BYTES, 48, (5, 6)))
    w._record_save_failure(req, source_quiescent=True)
    w._record_save_failure(req)
    assert _completions(w) == {(WINDOW_SAVE_CHANNEL, SaveOperationId(7, 0), False)}
    # a save without a window reports nothing on the window channel
    w._connector_completions.clear()
    w._record_save_failure(_req(window_save=None))
    assert not w._connector_completions
    # a save that ran reports its window's result, once
    ok = _req(window_save=WindowSaveSpec(b"\x55" * DIGEST_BYTES, 48, (5, 6)))
    w._save_window(ok, ok.window_save, None)
    assert _completions(w) == {(WINDOW_SAVE_CHANNEL, SaveOperationId(7, 0), True)}
    w._record_save_failure(ok)
    assert len(w._connector_completions) == 1
