# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The path of the per-token rows returned with a finished request: slots, the
slot store, the capture's rows, the transfer, and what refuses them."""

from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from conftest import atom_config_double

from atom.config import SpeculativeConfig
from atom.model_engine import token_rows
from atom.model_engine.token_rows import (
    TokenRowsCapture,
    TokenRowsStore,
    TokenRowsTransfer,
    row_slots,
    token_rows_refusal,
)

LAYERS, TOP_K = 3, 2
SHAPE = SimpleNamespace(
    num_layers=LAYERS,
    top_k=TOP_K,
    numpy_dtype=np.dtype(np.int32),
    torch_dtype=torch.int32,
)


def _rows(num_rows, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 100, (num_rows, LAYERS, TOP_K), dtype=np.int32)


# ── slots ──────────────────────────────────────────────────────────────────


def test_slots_follow_each_window_through_its_block_table():
    # A 5-row prefill from position 0, then a decode row at position 9.
    slots = row_slots(
        window_starts=[0, 9],
        num_tokens=[5, 1],
        block_tables=[[7, 2], [1, 3, 5]],
        block_size=4,
    )
    assert slots.tolist() == [28, 29, 30, 31, 8, 5 * 4 + 1]


def test_a_chunk_starts_where_its_window_starts():
    slots = row_slots([6], [3], [[4, 9, 2]], block_size=4)
    assert slots.tolist() == [9 * 4 + 2, 9 * 4 + 3, 2 * 4 + 0]


def test_a_row_past_the_block_table_is_refused():
    with pytest.raises(ValueError, match="past its request's block table"):
        row_slots([7], [2], [[0, 1]], block_size=4)


def test_an_empty_batch_has_no_slots():
    assert row_slots([], [], [], block_size=4).size == 0


# ── the slot store ─────────────────────────────────────────────────────────


def test_a_request_reads_back_the_rows_filed_under_its_slots():
    store = TokenRowsStore(SHAPE, num_blocks=4, block_size=4)
    table = [3, 1]
    rows = _rows(6)
    slots = row_slots([0], [6], [table], block_size=4)
    store.file((slots, rows))
    np.testing.assert_array_equal(store.read(table, 6), rows)


def test_a_prefix_hit_reads_the_rows_its_first_owner_filed():
    store = TokenRowsStore(SHAPE, num_blocks=4, block_size=4)
    first = _rows(8, seed=1)
    store.file((row_slots([0], [8], [[2, 0]], 4), first))
    # The second request shares block 2 and computes only its own tail.
    tail = _rows(3, seed=2)
    store.file((row_slots([4], [3], [[2, 3]], 4), tail))
    got = store.read([2, 3], 7)
    np.testing.assert_array_equal(got[:4], first[:4])
    np.testing.assert_array_equal(got[4:], tail)


def test_reading_past_the_block_table_is_refused():
    store = TokenRowsStore(SHAPE, num_blocks=4, block_size=4)
    with pytest.raises(ValueError, match="need 3 blocks"):
        store.read([0, 1], 9)


def test_rows_and_slots_must_pair():
    store = TokenRowsStore(SHAPE, num_blocks=4, block_size=4)
    with pytest.raises(ValueError, match="2 rows for 3 slots"):
        store.file((np.arange(3), _rows(2)))


def test_a_store_larger_than_memory_costs_only_the_slots_filed():
    # A DeepSeek-V4 pool's indexer rows: 1.6 TB of address space.
    wide = SimpleNamespace(num_layers=21, top_k=512, numpy_dtype=np.dtype(np.int32))
    store = TokenRowsStore(wide, num_blocks=146_000, block_size=256)
    assert store.by_slot.nbytes > 1 << 40
    last = store.by_slot.shape[0] - 1
    rows = np.full((1, 21, 512), 7, dtype=np.int32)
    store.file((np.array([last]), rows))
    assert store.by_slot[last, 20, 511] == 7
    assert not store.by_slot[last - 1].any()


# ── the capture ────────────────────────────────────────────────────────────


def test_a_forward_larger_than_the_buffer_is_refused():
    capture = TokenRowsCapture(SHAPE, max_rows=2, device="cpu")
    with pytest.raises(RuntimeError, match="exceeds the 2 rows"):
        capture.layer_rows(3, 0)


def test_the_copied_rows_survive_the_next_forward():
    capture = TokenRowsCapture(SHAPE, max_rows=4, device="cpu")
    capture.layer_rows(1, 0).copy_(torch.tensor([[1, 2]]))
    kept = capture.rows(1)
    capture.layer_rows(1, 0).copy_(torch.tensor([[3, 4]]))
    assert kept[0, 0].tolist() == [1, 2]


# ── the transfer ───────────────────────────────────────────────────────────


class _SyncQueue:
    """`D2HQueue`'s interface, copying at send: no device here."""

    def __init__(self, capacity, stream):
        self.pending = deque()

    def send(self, source, *, ready=None):
        self.pending.append(source.numpy().copy())

    def receive(self):
        return self.pending.popleft() if self.pending else None

    def drain(self):
        self.pending.clear()


def _transfer(monkeypatch, deferred):
    monkeypatch.setattr(token_rows, "D2HQueue", _SyncQueue)
    capture = TokenRowsCapture(SHAPE, max_rows=8, device="cpu")
    return capture, TokenRowsTransfer(capture, stream=None, deferred=deferred)


def _forward(capture, transfer, slots, first_id):
    ids = torch.arange(first_id, first_id + len(slots) * TOP_K, dtype=torch.int32)
    for layer in range(LAYERS):
        capture.layer_rows(len(slots), layer).copy_(ids.view(-1, TOP_K))
    transfer.send(SimpleNamespace(row_slots=np.asarray(slots, dtype=np.int64)))


def test_undeferred_rows_come_back_with_their_own_forward(monkeypatch):
    capture, transfer = _transfer(monkeypatch, deferred=False)
    _forward(capture, transfer, [4, 5], first_id=0)
    slots, rows = transfer.receive()
    assert slots.tolist() == [4, 5]
    assert rows[:, 0].tolist() == [[0, 1], [2, 3]]


def test_deferred_rows_come_back_a_forward_late(monkeypatch):
    capture, transfer = _transfer(monkeypatch, deferred=True)
    _forward(capture, transfer, [4, 5], first_id=0)
    assert transfer.receive() is None
    _forward(capture, transfer, [9], first_id=6)
    slots, rows = transfer.receive()
    assert slots.tolist() == [4, 5]
    assert rows[:, 1].tolist() == [[0, 1], [2, 3]]


def test_a_batch_without_slots_takes_its_turn_and_returns_nothing(monkeypatch):
    capture, transfer = _transfer(monkeypatch, deferred=True)
    transfer.send(SimpleNamespace())  # warmup
    _forward(capture, transfer, [3], first_id=0)
    assert transfer.receive() is None
    _forward(capture, transfer, [1], first_id=2)
    assert transfer.receive()[0].tolist() == [3]


def test_clean_drops_what_is_in_flight(monkeypatch):
    capture, transfer = _transfer(monkeypatch, deferred=True)
    _forward(capture, transfer, [3], first_id=0)
    transfer.clean()
    _forward(capture, transfer, [1], first_id=2)
    assert transfer.receive() is None


# ── refusals ───────────────────────────────────────────────────────────────


def test_a_plain_tp_deployment_is_accepted():
    assert token_rows_refusal(atom_config_double(tensor_parallel_size=8)) is None


@pytest.mark.parametrize(
    "overrides, refusal",
    [
        (
            {"speculative_config": SpeculativeConfig.__new__(SpeculativeConfig)},
            "speculative decoding",
        ),
        ({"kv_transfer_config": {"kv_role": "kv_both"}}, "KV transfer"),
        ({"enable_rapidserve": True}, "disaggregated serving"),
        ({"enable_dp_attention": True}, "data parallelism"),
        ({"enable_tbo": True}, "two-batch overlap"),
        ({"pipeline_parallel_size": 2}, "pipeline parallelism"),
        ({"sequence_parallel_size": 2}, "sequence parallelism"),
        ({"prefill_context_parallel_size": 2}, "context parallelism"),
        ({"replay_history_tokens": 2}, "n-gram history"),
        ({"state_replay_tokens": 128}, "bounded state replay"),
    ],
)
def test_features_that_compute_rows_elsewhere_are_refused(overrides, refusal):
    assert refusal in token_rows_refusal(atom_config_double(**overrides))


def test_data_parallel_ranks_are_refused():
    config = atom_config_double()
    config.parallel_config.data_parallel_size = 2
    assert token_rows_refusal(config) == "data parallelism"
