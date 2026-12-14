# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Routed-experts return: slots, the slot store, the capture, the transfer,
the refusals, and the scheduler carrying rows from forward to finished seq."""

from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from conftest import MockConfig, atom_config_double

from atom.config import SpeculativeConfig
from atom.model_engine import routed_experts as routed
from atom.model_engine.routed_experts import (
    RoutedExpertsCapture,
    RoutedExpertsShape,
    RoutedExpertsStore,
    RoutedExpertsTransfer,
    routed_experts_refusal,
    routed_slots,
)
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import SequenceStatus
from atom.sampling_params import SamplingParams

LAYERS, TOP_K, EXPERTS = 3, 2, 8
SHAPE = RoutedExpertsShape(LAYERS, TOP_K, EXPERTS)


def _routes(num_rows, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, EXPERTS, (num_rows, LAYERS, TOP_K), dtype=np.uint8)


# ── slots ──────────────────────────────────────────────────────────────────


def test_slots_follow_each_window_through_its_block_table():
    # A 5-row prefill from position 0, then a decode row at position 9.
    slots = routed_slots(
        window_starts=[0, 9],
        num_tokens=[5, 1],
        block_tables=[[7, 2], [1, 3, 5]],
        block_size=4,
    )
    assert slots.tolist() == [28, 29, 30, 31, 8, 5 * 4 + 1]


def test_a_chunk_starts_where_its_window_starts():
    slots = routed_slots([6], [3], [[4, 9, 2]], block_size=4)
    assert slots.tolist() == [9 * 4 + 2, 9 * 4 + 3, 2 * 4 + 0]


def test_a_row_past_the_block_table_is_refused():
    with pytest.raises(ValueError, match="past its request's block table"):
        routed_slots([7], [2], [[0, 1]], block_size=4)


def test_an_empty_batch_has_no_slots():
    assert routed_slots([], [], [], block_size=4).size == 0


# ── the slot store ─────────────────────────────────────────────────────────


def test_a_request_reads_back_the_rows_filed_under_its_slots():
    store = RoutedExpertsStore(SHAPE, num_blocks=4, block_size=4)
    table = [3, 1]
    rows = _routes(6)
    slots = routed_slots([0], [6], [table], block_size=4)
    store.file((slots, rows))
    np.testing.assert_array_equal(store.read(table, 6), rows)


def test_a_prefix_hit_reads_the_rows_its_first_owner_filed():
    store = RoutedExpertsStore(SHAPE, num_blocks=4, block_size=4)
    first = _routes(8, seed=1)
    store.file((routed_slots([0], [8], [[2, 0]], 4), first))
    # The second request shares block 2 and computes only its own tail.
    tail = _routes(3, seed=2)
    store.file((routed_slots([4], [3], [[2, 3]], 4), tail))
    got = store.read([2, 3], 7)
    np.testing.assert_array_equal(got[:4], first[:4])
    np.testing.assert_array_equal(got[4:], tail)


def test_reading_past_the_block_table_is_refused():
    store = RoutedExpertsStore(SHAPE, num_blocks=4, block_size=4)
    with pytest.raises(ValueError, match="need 3 blocks"):
        store.read([0, 1], 9)


def test_rows_and_slots_must_pair():
    store = RoutedExpertsStore(SHAPE, num_blocks=4, block_size=4)
    with pytest.raises(ValueError, match="2 routed rows for 3 slots"):
        store.file((np.arange(3), _routes(2)))


def test_ids_widen_past_256_experts():
    assert RoutedExpertsShape(1, 1, 256).numpy_dtype == np.uint8
    assert RoutedExpertsShape(1, 1, 384).numpy_dtype == np.int16
    assert RoutedExpertsShape(1, 1, 384).torch_dtype == torch.int16


def test_the_shape_comes_from_the_moe_config():
    hf = SimpleNamespace(
        num_hidden_layers=43, num_experts_per_tok=6, n_routed_experts=256
    )
    assert RoutedExpertsShape.from_hf_config(hf) == RoutedExpertsShape(43, 6, 256)
    with pytest.raises(ValueError, match="needs a MoE model"):
        RoutedExpertsShape.from_hf_config(
            SimpleNamespace(num_hidden_layers=2, num_experts_per_tok=1)
        )


# ── the capture ────────────────────────────────────────────────────────────


def test_each_layer_writes_its_column_and_a_fused_shared_id_is_dropped():
    capture = RoutedExpertsCapture(SHAPE, max_rows=8, device="cpu")
    # With a fused shared expert, select_experts appends its id (= EXPERTS).
    ids = torch.tensor([[1, 5, EXPERTS], [7, 0, EXPERTS]], dtype=torch.int32)
    capture.record(2, ids)
    assert capture.rows(2)[:, 2].tolist() == [[1, 5], [7, 0]]
    assert capture.layers_seen == {2}


def test_an_mtp_layer_past_the_target_is_not_recorded():
    capture = RoutedExpertsCapture(SHAPE, max_rows=8, device="cpu")
    capture.record(LAYERS, torch.zeros((2, TOP_K), dtype=torch.int32))
    assert capture.layers_seen == set()


def test_a_forward_larger_than_the_buffer_is_refused():
    capture = RoutedExpertsCapture(SHAPE, max_rows=2, device="cpu")
    with pytest.raises(RuntimeError, match="exceeds the 2 rows"):
        capture.record(0, torch.zeros((3, TOP_K), dtype=torch.int32))


def test_the_copied_rows_survive_the_next_forward():
    capture = RoutedExpertsCapture(SHAPE, max_rows=4, device="cpu")
    capture.record(0, torch.tensor([[1, 2]], dtype=torch.int32))
    kept = capture.rows(1)
    capture.record(0, torch.tensor([[3, 4]], dtype=torch.int32))
    assert kept[0, 0].tolist() == [1, 2]


def test_layers_record_only_while_a_capture_is_installed():
    capture = RoutedExpertsCapture(SHAPE, max_rows=4, device="cpu")
    ids = torch.tensor([[1, 2]], dtype=torch.int32)
    # Without a capture the layer is not even read: this one has no layer_id.
    routed.capture_routed_experts(object(), ids)
    routed.set_routed_experts_capture(capture)
    try:
        routed.capture_routed_experts(SimpleNamespace(layer_id=1), ids)
    finally:
        routed.set_routed_experts_capture(None)
    assert capture.layers_seen == {1}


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
    monkeypatch.setattr(routed, "D2HQueue", _SyncQueue)
    capture = RoutedExpertsCapture(SHAPE, max_rows=8, device="cpu")
    return capture, RoutedExpertsTransfer(capture, stream=None, deferred=deferred)


def _forward(capture, transfer, slots, first_id):
    ids = torch.arange(first_id, first_id + len(slots) * TOP_K, dtype=torch.int32)
    for layer in range(LAYERS):
        capture.record(layer, ids.view(-1, TOP_K))
    transfer.send(SimpleNamespace(routed_slots=np.asarray(slots, dtype=np.int64)))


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
    assert routed_experts_refusal(atom_config_double(tensor_parallel_size=8)) is None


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
        ({"enable_expert_parallel": True}, "expert parallelism"),
        ({"eplb_enable": True}, "expert load balancing"),
        ({"enable_tbo": True}, "two-batch overlap"),
        ({"pipeline_parallel_size": 2}, "pipeline parallelism"),
        ({"sequence_parallel_size": 2}, "sequence parallelism"),
        ({"prefill_context_parallel_size": 2}, "context parallelism"),
        ({"replay_history_tokens": 2}, "n-gram history"),
    ],
)
def test_features_that_compute_rows_elsewhere_are_refused(overrides, refusal):
    assert refusal in routed_experts_refusal(atom_config_double(**overrides))


def test_data_parallel_ranks_are_refused():
    config = atom_config_double()
    config.parallel_config.data_parallel_size = 2
    assert routed_experts_refusal(config) == "data parallelism"


# ── the scheduler ──────────────────────────────────────────────────────────


def _scheduler(**overrides):
    hf = SimpleNamespace(
        architectures=["LlamaForCausalLM"],
        sliding_window=128,
        num_hidden_layers=LAYERS,
        num_experts_per_tok=TOP_K,
        n_routed_experts=EXPERTS,
    )
    return Scheduler(
        MockConfig(enable_return_routed_experts=True, hf_config=hf, **overrides)
    )


def _step(scheduler, seq, token, rows):
    """One forward: schedule it, then hand back `token` with its rows.

    Also returns the block table as scheduled: finishing empties it.
    """
    batch, _ = scheduler.schedule()
    table = list(seq.block_table)
    output = ScheduledBatchOutput(
        req_ids=[seq.id],
        token_ids=[(token,)],
        num_rejected=None,
        num_bonus=None,
        draft_token_ids=None,
    )
    output.routed_experts = (batch.routed_slots, rows)
    finished = scheduler.postprocess(list(scheduler.running), output, batch=batch)
    return batch.routed_slots.tolist(), table, finished


def test_a_finished_request_carries_every_row_but_its_last_tokens(seq_factory):
    scheduler = _scheduler()
    sp = SamplingParams(max_tokens=2, ignore_eos=True)
    seq = seq_factory([1, 2, 3, 4], sampling_params=sp)
    scheduler.add(seq)
    rows = _routes(5)

    slots, table, finished = _step(scheduler, seq, 10, rows[:4])
    assert slots == [table[0] * 4 + i for i in range(4)]
    assert finished == []

    slots, table, finished = _step(scheduler, seq, 11, rows[4:])
    assert slots == [table[1] * 4]
    assert finished == [seq]
    np.testing.assert_array_equal(seq.routed_experts, rows)


def test_a_prefix_hit_returns_the_rows_it_did_not_compute(seq_factory):
    scheduler = _scheduler(enable_prefix_caching=True)
    sp = SamplingParams(max_tokens=1, ignore_eos=True)
    prompt = [1, 2, 3, 4, 5, 6, 7, 8]
    first = seq_factory(prompt, sampling_params=sp)
    scheduler.add(first)
    first_rows = _routes(8, seed=3)
    _, _, finished = _step(scheduler, first, 10, first_rows)
    assert finished == [first]

    second = seq_factory(prompt + [9], sampling_params=sp)
    scheduler.add(second)
    batch, _ = scheduler.schedule()
    computed = len(batch.routed_slots)
    assert computed < 9, "the shared prefix should have been a hit"
    output = ScheduledBatchOutput(
        req_ids=[second.id],
        token_ids=[(11,)],
        num_rejected=None,
        num_bonus=None,
        draft_token_ids=None,
    )
    tail = _routes(computed, seed=4)
    output.routed_experts = (batch.routed_slots, tail)
    assert scheduler.postprocess([second], output, batch=batch) == [second]
    np.testing.assert_array_equal(
        second.routed_experts[: 9 - computed], first_rows[: 9 - computed]
    )
    np.testing.assert_array_equal(second.routed_experts[9 - computed :], tail)


def test_a_preempted_request_returns_the_routes_its_output_was_sampled_with(
    seq_factory,
):
    scheduler = _scheduler()
    sp = SamplingParams(max_tokens=4, ignore_eos=True)
    seq = seq_factory([1, 2, 3, 4], sampling_params=sp)
    scheduler.add(seq)
    prefill, decode = _routes(4, seed=1), _routes(1, seed=2)
    _step(scheduler, seq, 10, prefill)
    _step(scheduler, seq, 11, decode)
    assert scheduler.preempt_running() == 1
    # The recompute refiles positions 0-5 with its own routes; only 5 is new.
    first = _routes(6, seed=3)
    *_, finished = _step(scheduler, seq, 12, first)
    assert finished == []
    assert scheduler.preempt_running() == 1
    second = _routes(7, seed=4)
    *_, finished = _step(scheduler, seq, 13, second)
    assert finished == [seq]
    np.testing.assert_array_equal(
        seq.routed_experts,
        np.concatenate([prefill, decode, first[5:6], second[6:7]]),
    )
    assert scheduler._kept_routes == {}
    assert seq.num_preempted == 2


def test_an_aborted_preempted_request_drops_the_routes_it_kept(seq_factory):
    scheduler = _scheduler()
    sp = SamplingParams(max_tokens=4, ignore_eos=True)
    seq = seq_factory([1, 2, 3, 4], sampling_params=sp)
    scheduler.add(seq)
    _step(scheduler, seq, 10, _routes(4))
    assert scheduler.preempt_running() == 1
    assert set(scheduler._kept_routes) == {seq.id}
    assert scheduler.abort_request(seq.id)
    assert scheduler._kept_routes == {}


def test_an_aborted_request_returns_no_rows(seq_factory):
    scheduler = _scheduler()
    seq = seq_factory([1, 2, 3, 4], sampling_params=SamplingParams(max_tokens=4))
    scheduler.add(seq)
    scheduler.schedule()
    seq.status = SequenceStatus.ABORTED
    output = ScheduledBatchOutput(
        req_ids=[],
        token_ids=[],
        num_rejected=None,
        num_bonus=None,
        draft_token_ids=None,
    )
    assert scheduler.postprocess(list(scheduler.running), output) == [seq]
    assert getattr(seq, "routed_experts", None) is None


def test_without_the_flag_nothing_is_filed(seq_factory):
    scheduler = Scheduler(MockConfig())
    assert scheduler.routed_experts is None
    scheduler.add(seq_factory([1, 2, 3, 4]))
    batch, _ = scheduler.schedule()
    assert not hasattr(batch, "routed_slots")
