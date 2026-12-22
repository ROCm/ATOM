# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Qwen3.8 PLE n-gram table in page-locked host memory, read over UVA.

These check `PleHostTable`'s shard addresses by following them the way the
kernel does, and its release, resume and sync; the kernel against the HBM
embedding it replaces, bit for bit, is
tests/gpu/test_qwen4_exp_ple_host_table.py.
"""

import ctypes
import gc
import threading
import weakref
from types import SimpleNamespace

import pytest
import torch
from qwen4_exp_ple_host_table_helpers import (
    DIM,
    NUM_SHARDS,
    SHARD_ROWS,
    TABLE_ROWS,
    _bitwise_equal,
    _host,
    _load,
    _probe_ids,
    _runner,
    _shards,
    _table,
    _updater,
    _weight,
)

from atom.model_ops.engram import host_memory
from atom.model_ops.qwen4_exp.ple_host_table import HostTableHooks, PleHostTable


def _follow(bases, ids, start, end, dtype, shard_rows=SHARD_ROWS):
    """The kernel's addressing on the host: row `i` is at
    `bases[i // shard_rows] + (i % shard_rows) * row_bytes`; another rank's
    rows are zeros."""
    row_bytes = DIM * dtype.itemsize
    out = torch.zeros(ids.numel(), DIM, dtype=dtype)
    for n, i in enumerate(ids.tolist()):
        if start <= i < end:
            address = int(bases[i // shard_rows]) + (i % shard_rows) * row_bytes
            raw = bytearray(ctypes.string_at(address, row_bytes))
            out[n] = torch.frombuffer(raw, dtype=dtype)
    return out


def _rows(table, ids):
    """`table[ids]`, gathered by bytes: indexing an FP8 CPU tensor is not
    implemented on every torch (2.9's `index_cpu`)."""
    return table.view(torch.uint8)[ids].view(table.dtype)


@pytest.fixture
def fake_pin(monkeypatch):
    """`pin_rows` as copies into fresh host memory, weakly kept in `pinned`;
    `fail_at` refuses one shard (by its first row), as a full page-locked pool
    would."""
    state = SimpleNamespace(calls=0, fail_at=None, pinned=[])

    def pin_rows(sources):
        state.calls += 1
        if state.fail_at is not None and state.calls == state.fail_at:
            return None
        pinned = tuple(s.clone() for s in sources)
        state.pinned += [weakref.ref(p) for p in pinned]
        return pinned

    monkeypatch.setattr(host_memory, "pin_rows", pin_rows)
    return state


@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float8_e4m3fn, torch.float8_e4m3fnuz]
)
def test_shard_addresses_find_every_row(fake_pin, dtype):
    table = _table(dtype)
    host = _host(dtype=dtype)
    _load(table, host)
    bases = host.shard_bases(NUM_SHARDS)
    assert host.on_host and fake_pin.calls == NUM_SHARDS
    assert host.pinned_bytes == table.nbytes
    ids = _probe_ids(TABLE_ROWS)
    assert _bitwise_equal(_follow(bases, ids, 0, TABLE_ROWS, dtype), _rows(table, ids))


@pytest.mark.parametrize("rank", [0, 1])
def test_tp_rank_holds_and_addresses_only_its_rows(fake_pin, rank):
    # Two ranks split the table mid-shard.
    table = _table(rows=SHARD_ROWS * NUM_SHARDS)
    rows = table.shape[0] // 2
    start, end = rank * rows, (rank + 1) * rows
    host = _host(start, end)
    _load(table, host, start, end)
    bases = host.shard_bases(NUM_SHARDS)
    assert host.pinned_bytes == table[start:end].nbytes
    for shard in range(NUM_SHARDS):
        assert (bases[shard] != 0) == (shard in host.shards)
    ids = _probe_ids(table.shape[0])
    expected = torch.where(
        ((ids >= start) & (ids < end))[:, None], table[ids], torch.zeros(())
    ).to(table.dtype)
    got = _follow(bases, ids, start, end, table.dtype)
    assert _bitwise_equal(got, expected)


@pytest.mark.parametrize("fail_at", [1, 4])
def test_refused_page_lock_moves_the_table_to_device_memory(fake_pin, fail_at):
    fake_pin.fail_at = fail_at
    table = _table()
    host = _host()
    _load(table, host)
    bases = host.shard_bases(NUM_SHARDS)
    assert not host.on_host
    assert host.pinned_bytes == 0
    # Shards after the refusal are not offered for page-locking at all.
    assert fake_pin.calls == fail_at
    # The table is the module's parameter now, as an HBM embedding's is.
    assert _bitwise_equal(host.weight.data, table)
    ids = _probe_ids(TABLE_ROWS)
    assert _bitwise_equal(_follow(bases, ids, 0, TABLE_ROWS, table.dtype), table[ids])


def test_a_missing_shard_is_an_error(fake_pin):
    table = _table()
    host = _host()
    for index, shard in enumerate(_shards(table)):
        if index != 2:
            host.load_rows(index, index * SHARD_ROWS, shard)
    with pytest.raises(ValueError, match=r"shards \[2\] were never loaded"):
        host.shard_bases(NUM_SHARDS)


class _Embedding(HostTableHooks, torch.nn.Module):
    """`_Qwen4ExpHostEmbedding` less the kernel, holding rows `[start, end)`;
    its shard loader hands over each shard's overlap, as
    `_embedding_shard_loader` does."""

    def __init__(self, dtype=torch.bfloat16, start=0, end=TABLE_ROWS):
        super().__init__()
        self.prefix, self.num_embeddings = "ple", TABLE_ROWS
        self.weight = _weight(dtype)
        self.weight.weight_loader = self._shard_loader
        if dtype.itemsize == 1:
            self.weight_scale = torch.nn.Parameter(torch.ones(1), requires_grad=False)
        self.register_buffer(
            "shard_bases", torch.zeros(NUM_SHARDS, dtype=torch.int64), persistent=False
        )
        self.table = PleHostTable(
            start, end, self.weight, SHARD_ROWS, torch.device("cpu"), "ple"
        )

    def _shard_loader(self, param, shard, index):
        first = index * SHARD_ROWS
        lo = max(first, self.table.vocab_start)
        hi = min(first + shard.shape[0], self.table.vocab_end)
        if lo < hi:
            self.load_shard(index, lo, shard[lo - first : hi - first])

    def bind(self):
        """What `process_weights_after_loading` does with the addresses."""
        self.shard_bases.copy_(self.table.shard_bases(NUM_SHARDS))


@pytest.mark.parametrize("fail_at", [None, 1, 4])
def test_releasing_the_weights_releases_the_table(fake_pin, monkeypatch, fail_at):
    """A table that fell back to HBM goes with the parameters, page-locked rows
    with the table; either comes back at a new address that the kernel's
    addresses follow."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    fake_pin.fail_at = fail_at
    table = _table()
    model = _Model()
    emb = model.ple.ngram_embedding
    _load(table, emb.table)
    emb.bind()
    runner = _runner(model)
    before = emb.shard_bases.clone()
    pinned = list(fake_pin.pinned)
    assert sum(ref() is not None for ref in pinned) == (
        NUM_SHARDS if fail_at is None else 0
    )
    pins = fake_pin.calls
    # The released HBM table, one block the heap could hand back as it was,
    # stays held, so the resumed one cannot come back where it was.
    held = emb.weight.data

    runner.release_memory(tags=["weights"])
    assert emb.weight.numel() == 0
    assert emb.table.pinned_bytes == 0
    gc.collect()
    assert all(ref() is None for ref in pinned)
    # Someone else takes the freed memory, so the resumed table cannot come
    # back where it was.
    squatters = [torch.empty_like(table)]
    squatters += [torch.empty_like(shard) for shard in _shards(table)]

    runner.resume_memory(tags=["weights"])
    if fail_at is None:
        assert emb.table.on_host
        assert fake_pin.calls == pins + NUM_SHARDS
        assert emb.table.pinned_bytes == table.nbytes
    else:
        assert fake_pin.calls == pins
        assert emb.weight.shape == table.shape
        assert int(emb.shard_bases[0]) == emb.weight.data_ptr()
    assert not torch.equal(emb.shard_bases, before)
    new = table.neg()
    assert _updater(model).update_weights(_sync_tensors(new, torch.ones(4, 4), True))
    del squatters, held
    ids = _probe_ids(TABLE_ROWS)
    got = _follow(emb.shard_bases, ids, 0, TABLE_ROWS, table.dtype)
    assert _bitwise_equal(got, new[ids])


@pytest.mark.parametrize("sleep_again", [False, True])
@pytest.mark.parametrize("shard", [0, 1])
@pytest.mark.parametrize("failure", ["rows", "fallback"])
def test_a_resume_that_runs_out_of_memory_can_be_retried(
    fake_pin, monkeypatch, failure, shard, sleep_again
):
    """A resume that fails at a shard -- its rows cannot be allocated, or
    page-locking is refused and the table does not fit on the device either
    -- keeps the shards it has not restored: the table stays released, a
    release frees the shards already back, and once memory is back a retry
    restores them and the sync after it is read where the addresses point."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    table = _table()
    model = _Model()
    emb = model.ple.ngram_embedding
    _load(table, emb.table)
    emb.bind()
    runner = _runner(model)
    runner.release_memory(tags=["weights"])

    empty, allocations = torch.empty, 0

    def scarce(*size, **kwargs):
        nonlocal allocations
        if len(size) == 2 and size[1] == DIM:
            allocations += 1
            if allocations == shard + 1 + (failure == "fallback"):
                raise RuntimeError("out of memory")
        return empty(*size, **kwargs)

    if failure == "fallback":
        fake_pin.fail_at = fake_pin.calls + shard + 1
    monkeypatch.setattr(torch, "empty", scarce)
    with pytest.raises(RuntimeError, match="out of memory"):
        runner.resume_memory(tags=["weights"])
    monkeypatch.setattr(torch, "empty", empty)
    fake_pin.fail_at = None
    with pytest.raises(ValueError, match="released; take its addresses after"):
        emb.table.shard_bases(NUM_SHARDS)
    if sleep_again:
        runner.release_memory(tags=["weights"])
        assert emb.table.pinned_bytes == 0

    runner.resume_memory(tags=["weights"])
    assert emb.table.on_host
    assert emb.table.pinned_bytes == table.nbytes
    new = table.neg()
    assert _updater(model).update_weights(_sync_tensors(new, torch.ones(4, 4), True))
    ids = _probe_ids(TABLE_ROWS)
    got = _follow(emb.shard_bases, ids, 0, TABLE_ROWS, table.dtype)
    assert _bitwise_equal(got, new[ids])


@pytest.mark.parametrize("shards", [False, True])
@pytest.mark.parametrize("fail_at", [None, 1])
def test_a_sync_between_release_and_resume_is_out_of_order(
    fake_pin, monkeypatch, fail_at, shards
):
    """Between release and resume the rows are released, not missing: a sync,
    or taking the addresses, says to wait for the resume."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    fake_pin.fail_at = fail_at
    table = _table()
    model = _Model()
    emb = model.ple.ngram_embedding
    _load(table, emb.table)
    emb.bind()
    runner = _runner(model)
    runner.release_memory(tags=["weights"])
    tensors = _sync_tensors(table.neg(), torch.ones(4, 4), shards)
    tensors = tensors[:NUM_SHARDS] if shards else tensors[:1]
    with pytest.raises(ValueError, match="released; sync its rows after the weights"):
        _updater(model).update_weights(tensors)
    with pytest.raises(ValueError, match="released; take its addresses after"):
        emb.table.shard_bases(NUM_SHARDS)
    runner.resume_memory(tags=["weights"])
    assert _updater(model).update_weights(tensors) == len(tensors)
    ids = _probe_ids(TABLE_ROWS)
    got = _follow(emb.shard_bases, ids, 0, TABLE_ROWS, table.dtype)
    assert _bitwise_equal(got, table.neg()[ids])


def test_resumed_rows_are_host_memory_whatever_the_default_device(fake_pin):
    """The rows a resume page-locks and the addresses it hands out are host
    tensors even under a device default (`ModelRunner` sets one while it
    builds the model): the page-locking copies with `memmove`. Entered as a
    `torch.device` context, the same device mode `set_default_device` enters:
    `set_default_device(None)` leaves `torch.get_default_device()` raising for
    every later test in the process."""
    table = _table()
    host = _host()
    _load(table, host)
    host.release()
    with torch.device("meta"):
        host.resume()
        bases = host.shard_bases(NUM_SHARDS)
    assert bases.device.type == "cpu"
    resumed = [ref() for ref in fake_pin.pinned[NUM_SHARDS:]]
    assert len(resumed) == NUM_SHARDS
    assert all(rows.device.type == "cpu" for rows in resumed)
    assert host.pinned_bytes == table.nbytes


class _HbmEmbedding(torch.nn.Module):
    """`_Qwen4ExpEmbedding` as the updater sees it: the `weight_loader` it
    inherits from `VocabParallelEmbedding` takes the whole table, and
    `sync_weight` (`_ShardsIntoWeight`) writes one checkpoint shard."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(_table(), requires_grad=False)

    def weight_loader(self, param, loaded_weight):
        param.data.copy_(loaded_weight)

    def sync_weight(self, param_name, tensor, shard_id=None):
        if param_name != "weight" or shard_id is None:
            return False
        self.weight.data.narrow(0, shard_id * SHARD_ROWS, tensor.shape[0]).copy_(tensor)
        return True


def test_shards_reach_a_module_that_also_has_a_whole_table_loader(fake_pin):
    """A packed name is offered to the module's `sync_weight` before its
    `weight_loader`, which would be handed a shard and its index and raise."""
    model = _Model()
    emb = model.ple.ngram_embedding = _HbmEmbedding()
    new = _table().neg()
    proj = torch.randn(4, 4)
    updated = _updater(model).update_weights(_sync_tensors(new, proj, True))
    assert updated == NUM_SHARDS + 1
    assert torch.equal(emb.weight, new)
    assert torch.equal(model.proj.weight, proj)


class _Model(torch.nn.Module):
    """The PLE table and one ordinary parameter, named as the trainer sends
    them: the table whole, or as the checkpoint's shards."""

    def __init__(self):
        super().__init__()
        self.packed_modules_mapping = {
            f".ngram_embedding.shard_{shard}.": (".ngram_embedding.", shard)
            for shard in range(NUM_SHARDS)
        }
        self.ple = torch.nn.Module()
        self.ple.ngram_embedding = _Embedding()
        self.proj = torch.nn.Linear(4, 4, bias=False)


def _sync_tensors(table, proj, shards):
    if not shards:
        return [("ple.ngram_embedding.weight", table), ("proj.weight", proj)]
    return [
        (f"ple.ngram_embedding.shard_{index}.weight", shard)
        for index, shard in enumerate(_shards(table))
    ] + [("proj.weight", proj)]


@pytest.mark.parametrize("shards", [False, True])
@pytest.mark.parametrize("fail_at", [None, 1])
def test_a_weight_sync_reaches_the_rows_the_lookup_reads(fake_pin, fail_at, shards):
    """The rows are written in place: nothing is page-locked again and the
    addresses do not move. A whole HBM fallback table is synced as `weight`."""
    fake_pin.fail_at = fail_at
    old, new = _table(), _table().neg()
    model = _Model()
    emb = model.ple.ngram_embedding
    _load(old, emb.table)
    emb.bind()
    before = emb.shard_bases.clone()
    pins = fake_pin.calls
    proj = torch.randn(4, 4)

    updated = _updater(model).update_weights(_sync_tensors(new, proj, shards))

    assert updated == (NUM_SHARDS + 1 if shards else 2)
    assert torch.equal(model.proj.weight, proj)
    assert torch.equal(emb.shard_bases, before)
    assert torch.equal(emb.table.shard_bases(NUM_SHARDS), before)
    assert fake_pin.calls == pins
    ids = _probe_ids(TABLE_ROWS)
    got = _follow(emb.shard_bases, ids, 0, TABLE_ROWS, new.dtype)
    assert _bitwise_equal(got, new[ids])


@pytest.mark.parametrize("fail_at", [None, 1])
def test_an_update_waits_for_the_lookups_once_before_any_row(
    fake_pin, monkeypatch, fail_at
):
    """The rows are written from the host, after one device-wide wait per
    update for the lookups of the step that ended -- not one per shard. A
    sync's completion may wait again, for its writes, once the rows are in."""
    fake_pin.fail_at = fail_at
    old, new = _table(), _table().neg()
    model = _Model()
    emb = model.ple.ngram_embedding
    _load(old, emb.table)
    emb.bind()
    ids = _probe_ids(TABLE_ROWS)

    def rows():
        return _follow(emb.shard_bases, ids, 0, TABLE_ROWS, old.dtype)

    waits = []
    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda device=None: waits.append((device, rows()))
    )
    updater = _updater(model, device="cuda")
    for before, after in ((old, new), (new, old)):
        waits.clear()
        shards = _sync_tensors(after, torch.ones(4, 4), True)[:NUM_SHARDS]
        assert updater.update_weights(shards) == NUM_SHARDS
        assert waits and {device for device, _ in waits} == {torch.device("cuda")}
        assert _bitwise_equal(waits[0][1], before[ids])
        assert all(_bitwise_equal(seen, after[ids]) for _, seen in waits[1:])
        assert _bitwise_equal(rows(), after[ids])


@pytest.mark.parametrize("rank", [0, 1])
def test_a_synced_table_writes_only_the_ranks_rows(fake_pin, rank):
    table = _table(rows=SHARD_ROWS * NUM_SHARDS)
    rows = table.shape[0] // 2
    start, end = rank * rows, (rank + 1) * rows
    host = _host(start, end)
    _load(table, host, start, end)
    bases = host.shard_bases(NUM_SHARDS)
    new = table.neg()
    host.sync_rows(0, new)
    # One checkpoint shard straddling the ranks' boundary.
    straddling = rows // SHARD_ROWS
    first = straddling * SHARD_ROWS
    new[first : first + SHARD_ROWS] = 2.0
    host.sync_rows(first, new[first : first + SHARD_ROWS])
    ids = _probe_ids(table.shape[0])
    expected = torch.where(
        ((ids >= start) & (ids < end))[:, None], new[ids], torch.zeros(())
    ).to(table.dtype)
    assert _bitwise_equal(_follow(bases, ids, start, end, table.dtype), expected)


def test_a_sync_the_table_cannot_take_is_an_error(fake_pin):
    table = _table()
    host = _host()
    _load(table, host)
    with pytest.raises(ValueError, match="expected \\[rows, 160\\]"):
        host.sync_rows(0, table[:, :8])
    partial = _host()
    _load(table, partial, shards=_shards(table)[:2])
    with pytest.raises(ValueError, match="never loaded"):
        partial.sync_rows(0, table)
    # Through the updater too: raised, not counted as skipped.
    model = _Model()
    _load(table, model.ple.ngram_embedding.table)
    updater = _updater(model)
    with pytest.raises(ValueError, match="expected \\[rows, 160\\]"):
        updater.update_weights([("ple.ngram_embedding.weight", table[:, :8])])
    with pytest.raises(ValueError, match=f"expected {TABLE_ROWS} n-gram rows"):
        updater.update_weights([("ple.ngram_embedding.weight", table[:8])])


def test_addresses_and_syncs_wait_for_a_load_in_flight(fake_pin):
    """`load_rows` page-locks outside the lock and records the rows under
    it; reading the addresses or syncing rows takes it too."""
    table = _table()
    host = _host()
    shards = _shards(table)
    threads = [
        threading.Thread(target=host.load_rows, args=(i, i * SHARD_ROWS, shard))
        for i, shard in enumerate(shards)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    done = {}
    with host._lock:
        for work in (
            lambda: done.update(bases=host.shard_bases(NUM_SHARDS)),
            lambda: done.update(synced=host.sync_rows(0, table.neg())),
        ):
            thread = threading.Thread(target=work)
            thread.start()
            thread.join(0.2)
            assert thread.is_alive() and not done
            threads.append(thread)
    for thread in threads:
        thread.join()
    ids = _probe_ids(TABLE_ROWS)
    assert set(done) == {"bases", "synced"}
    got = _follow(done["bases"], ids, 0, TABLE_ROWS, table.dtype)
    assert _bitwise_equal(got, table.neg()[ids])


@pytest.mark.parametrize("start", [0, 100])
@pytest.mark.parametrize("fail_at", [None, 1])
def test_an_fp8_table_syncs_where_its_rows_are(fake_pin, fail_at, start):
    """The whole FP8 table by its own name, on the host or in HBM, at TP1 or
    as the second TP rank: the module writes this rank's rows, ahead of the
    updater's FP8 branch (which would copy the whole table into them). BF16
    rows raise."""
    fake_pin.fail_at = fail_at
    dtype = torch.float8_e4m3fn
    model = _Model()
    emb = model.ple.ngram_embedding = _Embedding(dtype, start)
    _load(_table(dtype), emb.table, start)
    emb.bind()
    new = _table().neg().to(dtype)
    updater = _updater(model)
    assert updater.update_weights([("ple.ngram_embedding.weight", new)]) == 1
    with pytest.raises(ValueError, match="expected torch.float8_e4m3fn n-gram rows"):
        updater.update_weights([("ple.ngram_embedding.weight", new.bfloat16())])
    ids = torch.arange(start, TABLE_ROWS)
    got = _follow(emb.shard_bases, ids, start, TABLE_ROWS, dtype)
    assert _bitwise_equal(got, _rows(new, ids))
