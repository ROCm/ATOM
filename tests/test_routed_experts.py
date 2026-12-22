# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Routed experts returned for an RL trainer's routing replay
(`Config.enable_return_routed_experts`): recorded at each layer's logical
routing, carried back per request and position, assembled per sequence."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def atom():
    """One import of each, so the MoE layer reads the recorder set here."""
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            moe=load("atom.model_ops.moe"),
            routed=load("atom.model_ops.routed_experts"),
            runner=load("atom.model_engine.model_runner"),
            scheduler=load("atom.model_engine.scheduler"),
            sequence=load("atom.model_engine.sequence"),
            config=load("atom.config"),
        )


@pytest.fixture
def recorder(atom):
    recorder = atom.routed.RoutedExpertsRecorder(
        num_layers=2, top_k=2, max_rows=4, device="cpu"
    )
    atom.routed.set_routed_experts_recorder(recorder)
    yield recorder
    atom.routed.set_routed_experts_recorder(None)


def test_a_layer_records_its_rows_and_routed_columns(atom, recorder):
    """The routed columns only: a fused shared column follows them."""
    ids = torch.tensor([[5, 7, 9], [1, 2, 9], [3, 4, 9]], dtype=torch.int32)
    atom.routed.record_routed_experts(SimpleNamespace(layer_id=1), ids)
    assert recorder.rows[:3, 1].tolist() == [[5, 7], [1, 2], [3, 4]]
    assert (recorder.rows[:, 0] == -1).all() and (recorder.rows[3] == -1).all()


def test_a_draft_layer_is_not_recorded_and_overflow_raises(atom, recorder):
    ids = torch.zeros(2, 2, dtype=torch.int32)
    atom.routed.record_routed_experts(SimpleNamespace(layer_id=2), ids)
    assert (recorder.rows == -1).all()
    with pytest.raises(RuntimeError, match="past the 4"):
        recorder.record(0, torch.zeros(5, 2, dtype=torch.int32))


def _routing_layer(moe, fused_routes):
    layer = object.__new__(moe.FusedMoE)
    torch.nn.Module.__init__(layer)
    layer.layer_id = 0
    layer.fused_route = lambda logits: fused_routes
    ids = torch.tensor([[3, 1]], dtype=torch.int32)
    layer.quant_method = SimpleNamespace(
        select_experts=lambda layer, x, logits: (torch.ones(1, 2), ids)
    )
    return layer


@pytest.mark.parametrize("recording", [False, True])
def test_a_recorded_forward_routes_logically(atom, recorder, recording):
    """A fused route's ids are placed, physical ones; recording, the layer
    routes logically and records that."""
    if not recording:
        atom.routed.set_routed_experts_recorder(None)
    placed = (torch.ones(1, 2), torch.tensor([[8, 9]], dtype=torch.int32))
    layer = _routing_layer(atom.moe, placed)
    _, ids, was_placed = layer._route(torch.zeros(1, 4), torch.zeros(1, 4), True)
    assert was_placed is not recording
    assert ids.tolist() == ([[3, 1]] if recording else [[8, 9]])
    if recording:
        assert recorder.rows[0, 0].tolist() == [3, 1]


def _config(**overrides):
    fields = {
        "enable_return_routed_experts": True,
        "enable_prefix_caching": False,
        "min_final_prefill_rows": 0,
        "speculative_config": None,
        "eplb_enable": False,
        "fake_eplb": False,
        "enable_tbo": False,
        "enable_tbo_decode": False,
        "pipeline_parallel_size": 1,
        "enable_dp_attention": False,
        "enable_rapidserve": False,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


@pytest.mark.parametrize(
    "overrides, refused",
    [
        ({"enable_prefix_caching": True}, "prefix caching"),
        ({"min_final_prefill_rows": 128}, "decoder SWA bounded replay"),
        ({"speculative_config": object()}, "speculative decoding"),
        ({"eplb_enable": True}, "EPLB"),
        ({"enable_tbo": True}, "TBO"),
        ({"pipeline_parallel_size": 2}, "pipeline parallelism"),
        ({"enable_dp_attention": True}, "--enable-dp-attention"),
        ({"enable_rapidserve": True}, "RapidServe"),
    ],
)
def test_what_returned_routing_cannot_cover_is_refused(atom, overrides, refused):
    Config = atom.config.Config
    with pytest.raises(ValueError, match=refused):
        Config._validate_routed_experts(_config(**overrides))
    Config._validate_routed_experts(_config())
    off = _config(**overrides)
    off.enable_return_routed_experts = False
    Config._validate_routed_experts(off)


class _Done:
    def synchronize(self):
        pass


def _runner(atom, deferred):
    runner = object.__new__(atom.runner.ModelRunner)
    runner.tokenID_processor = SimpleNamespace(is_deferred_out=deferred)
    runner._routed_experts_pending = []
    for step, req_ids in enumerate(([10, 11], [11])):
        counts = np.array([3, 1][: len(req_ids)])
        rows = torch.arange(int(counts.sum()) * 2, dtype=torch.int16).view(-1, 1, 2)
        runner._routed_experts_pending.append(
            (
                _Done(),
                rows + 100 * step,
                None,
                req_ids,
                np.array([0, 4])[: len(req_ids)],
                counts,
            )
        )
    return runner


@pytest.mark.parametrize("deferred", [False, True])
def test_an_output_carries_the_forwards_behind_it(atom, deferred):
    """Deferred, the newest forward's tokens come back next step, and so do its
    routed experts."""
    runner = _runner(atom, deferred)
    output = atom.scheduler.ScheduledBatchOutput([], [], None, None, None)
    routed = runner._with_routed_experts(output).routed_experts

    assert [(req, start, rows.tolist()) for req, start, rows in routed[:2]] == [
        (10, 0, [[[0, 1]], [[2, 3]], [[4, 5]]]),
        (11, 4, [[[6, 7]]]),
    ]
    assert len(routed) == (2 if deferred else 3)
    assert len(runner._routed_experts_pending) == (1 if deferred else 0)
    if deferred:
        rest = runner._with_routed_experts(output, include_newest=True).routed_experts
        assert [(req, start) for req, start, _ in rest] == [(11, 0)]


def test_a_sequence_assembles_its_rows_by_position(atom):
    """Rows for every position but the last; a recomputed position keeps the
    later rows, a position past the sequence is dropped."""
    Sequence = atom.sequence.Sequence

    def row(value):
        return np.full((1, 2, 2), value, dtype=np.int16)

    seq = SimpleNamespace(
        num_tokens=4,
        routed_experts_chunks=[
            (0, np.concatenate([row(1), row(2)])),
            (1, row(7)),
            (2, row(3)),
            (3, row(4)),
        ],
    )
    out = Sequence.routed_experts(seq)
    assert out.shape == (3, 2, 2) and out.dtype == np.int16
    assert out[:, 0, 0].tolist() == [1, 7, 3]
    assert Sequence.routed_experts(SimpleNamespace(routed_experts_chunks=[])) is None
