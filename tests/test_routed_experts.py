# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Routed-experts return: the shape, the capture, the refusals, and the
scheduler carrying rows from forward to finished seq. The path the rows take is
in `test_token_rows.py`."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from conftest import MockConfig, atom_config_double

from atom.model_engine import routed_experts as routed
from atom.model_engine.routed_experts import (
    RoutedExpertsCapture,
    RoutedExpertsShape,
    routed_experts_refusal,
)
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import SequenceStatus
from atom.sampling_params import SamplingParams

LAYERS, TOP_K, EXPERTS = 3, 2, 8
SHAPE = RoutedExpertsShape(LAYERS, TOP_K, EXPERTS)


def _routes(num_rows, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, EXPERTS, (num_rows, LAYERS, TOP_K), dtype=np.uint8)


# ── the shape ──────────────────────────────────────────────────────────────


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


# ── refusals ───────────────────────────────────────────────────────────────


def test_a_plain_tp_deployment_is_accepted():
    assert routed_experts_refusal(atom_config_double(tensor_parallel_size=8)) is None


@pytest.mark.parametrize(
    "overrides, refusal",
    [
        # What refuses any forward's rows (`token_rows_refusal`) ...
        ({"enable_tbo": True}, "two-batch overlap"),
        # ... and what moves the experts.
        ({"enable_expert_parallel": True}, "expert parallelism"),
        ({"eplb_enable": True}, "expert load balancing"),
    ],
)
def test_features_that_route_elsewhere_are_refused(overrides, refusal):
    assert routed_experts_refusal(atom_config_double(**overrides)) == refusal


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
    output.token_rows["routed_experts"] = (batch.row_slots, rows)
    finished = scheduler.postprocess(list(scheduler.running), output, batch=batch)
    return batch.row_slots.tolist(), table, finished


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
    computed = len(batch.row_slots)
    assert computed < 9, "the shared prefix should have been a hit"
    output = ScheduledBatchOutput(
        req_ids=[second.id],
        token_ids=[(11,)],
        num_rejected=None,
        num_bonus=None,
        draft_token_ids=None,
    )
    tail = _routes(computed, seed=4)
    output.token_rows["routed_experts"] = (batch.row_slots, tail)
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
    assert scheduler._kept_rows == {}
    assert seq.num_preempted == 2


def test_an_aborted_preempted_request_drops_the_routes_it_kept(seq_factory):
    scheduler = _scheduler()
    sp = SamplingParams(max_tokens=4, ignore_eos=True)
    seq = seq_factory([1, 2, 3, 4], sampling_params=sp)
    scheduler.add(seq)
    _step(scheduler, seq, 10, _routes(4))
    assert scheduler.preempt_running() == 1
    assert set(scheduler._kept_rows) == {seq.id}
    assert scheduler.abort_request(seq.id)
    assert scheduler._kept_rows == {}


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
    assert scheduler.token_rows == {}
    scheduler.add(seq_factory([1, 2, 3, 4]))
    batch, _ = scheduler.schedule()
    assert not hasattr(batch, "row_slots")
