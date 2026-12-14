# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Indexer top-k return: the shape, the capture, the refusals, and the
scheduler carrying rows from forward to finished seq. The path the rows take is
in `test_token_rows.py`."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from conftest import MockConfig, atom_config_double

from atom.model_engine import indexer_topk
from atom.model_engine.indexer_topk import (
    IndexerTopkCapture,
    IndexerTopkShape,
    indexer_topk_refusal,
)
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.sampling_params import SamplingParams

# Layers 1 and 3 of four select; the ratios run on into the MTP layer.
RATIOS = (0, 4, 128, 4, 4)
TOP_K = 3
SHAPE = IndexerTopkShape(layer_ids=(1, 3), top_k=TOP_K)


def _hf(**overrides):
    fields = {
        "architectures": ["LlamaForCausalLM"],
        "sliding_window": 128,
        "num_hidden_layers": 4,
        "compress_ratios": list(RATIOS),
        "index_topk": TOP_K,
        "num_experts_per_tok": 2,
        "n_routed_experts": 8,
    }
    return SimpleNamespace(**(fields | overrides))


def _selection(num_rows, seed=0):
    """Rows as an indexer returns them: ids, then -1 where a token sees fewer."""
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, 50, (num_rows, SHAPE.num_layers, TOP_K), dtype=np.int32)
    rows[: min(num_rows, 2), :, 1:] = -1
    return rows


# ── the shape ──────────────────────────────────────────────────────────────


def test_the_shape_is_the_targets_ratio_4_layers_and_index_topk():
    assert IndexerTopkShape.from_hf_config(_hf()) == SHAPE
    assert SHAPE.num_layers == 2
    assert SHAPE.numpy_dtype == np.int32
    assert SHAPE.torch_dtype == torch.int32


@pytest.mark.parametrize(
    "missing", [{"compress_ratios": None}, {"compress_ratios": [0, 128, 0, 0]}]
)
def test_a_model_without_indexer_layers_is_refused(missing):
    with pytest.raises(ValueError, match="needs a DeepSeek-V4 model"):
        IndexerTopkShape.from_hf_config(_hf(**missing))


def test_a_model_without_index_topk_is_refused():
    hf = _hf()
    del hf.index_topk
    with pytest.raises(ValueError, match="needs a DeepSeek-V4 model"):
        IndexerTopkShape.from_hf_config(hf)


# ── the capture ────────────────────────────────────────────────────────────


def test_each_indexer_layer_writes_its_column_sentinels_included():
    capture = IndexerTopkCapture(SHAPE, max_rows=8, device="cpu")
    first = torch.tensor([[-1, -1, -1], [4, 0, -1]], dtype=torch.int32)
    second = torch.tensor([[7, -1, -1], [2, 9, 5]], dtype=torch.int32)
    capture.record(1, first)
    capture.record(3, second)
    rows = capture.rows(2)
    assert rows.dtype == torch.int32
    assert rows[:, 0].tolist() == first.tolist()
    assert rows[:, 1].tolist() == second.tolist()


def test_a_layer_that_is_not_the_targets_is_not_recorded():
    capture = IndexerTopkCapture(SHAPE, max_rows=4, device="cpu")
    # Layer 4 is the MTP's ratio-4 layer; layer 2 has no indexer.
    for layer in (2, 4):
        capture.record(layer, torch.ones((2, TOP_K), dtype=torch.int32))
    assert not capture.rows(2).any()


@pytest.mark.parametrize("num_rows", [7, 8])
def test_striped_rows_are_recorded_in_forward_order(num_rows):
    """Under a striped split the indexer returns a `[:rows]` view over the
    ranks' slots, rank r's rows r, r + world, ... in slot r."""
    world = 4
    stride = -(-num_rows // world)
    in_order = torch.arange(num_rows * TOP_K, dtype=torch.int32).view(num_rows, TOP_K)
    slots = torch.full((world * stride, TOP_K), -7, dtype=torch.int32)
    for row in range(num_rows):
        slots[row % world * stride + row // world] = in_order[row]
    split = SimpleNamespace(stripe=True, world=world, stride=stride)

    capture = IndexerTopkCapture(SHAPE, max_rows=8, device="cpu")
    capture.record(3, slots[:num_rows], split)
    assert capture.rows(num_rows)[:, 1].tolist() == in_order.tolist()


@pytest.mark.parametrize(
    "split",
    [
        None,
        SimpleNamespace(stripe=False, world=4, stride=2),
        SimpleNamespace(stripe=True, world=1, stride=5),
    ],
)
def test_rows_in_order_are_recorded_as_they_are(split):
    capture = IndexerTopkCapture(SHAPE, max_rows=8, device="cpu")
    topk = torch.arange(5 * TOP_K, dtype=torch.int32).view(5, TOP_K)
    capture.record(1, topk, split)
    assert capture.rows(5)[:, 0].tolist() == topk.tolist()


def test_layers_record_only_while_a_capture_is_installed():
    capture = IndexerTopkCapture(SHAPE, max_rows=4, device="cpu")
    topk = torch.tensor([[1, 2, 3]], dtype=torch.int32)
    # Without a capture neither the layer nor the metadata is read.
    indexer_topk.capture_indexer_topk(object(), topk, object())
    indexer_topk.set_indexer_topk_capture(capture)
    try:
        # Metadata without index rows: a forward with no row split.
        indexer_topk.capture_indexer_topk(
            SimpleNamespace(layer_id=1), topk, SimpleNamespace()
        )
        striped = SimpleNamespace(
            index_rows=SimpleNamespace(
                split=SimpleNamespace(stripe=True, world=2, stride=1)
            )
        )
        slots = torch.tensor([[4, 5, 6], [0, 0, 0]], dtype=torch.int32)
        indexer_topk.capture_indexer_topk(
            SimpleNamespace(layer_id=3), slots[:1], striped
        )
    finally:
        indexer_topk.set_indexer_topk_capture(None)
    assert capture.rows(1).tolist() == [[[1, 2, 3], [4, 5, 6]]]


# ── refusals ───────────────────────────────────────────────────────────────


def _config(hf=None, **overrides):
    return atom_config_double(hf_config=hf or _hf(), **overrides)


def test_a_plain_tp_deployment_is_accepted():
    assert indexer_topk_refusal(_config(tensor_parallel_size=8)) is None
    # What moves experts leaves the selections where they are.
    assert indexer_topk_refusal(_config(enable_expert_parallel=True)) is None


@pytest.mark.parametrize(
    "overrides, refusal",
    [
        # What refuses any forward's rows (`token_rows_refusal`) ...
        ({"state_replay_tokens": 128}, "bounded state replay"),
        # ... and a forward whose layers run once per segment.
        ({"enable_mixed_prefill_decode": True}, "mixed prefill-decode"),
    ],
)
def test_features_that_select_elsewhere_are_refused(overrides, refusal):
    assert indexer_topk_refusal(_config(**overrides)) == refusal


def test_layers_that_reuse_a_selection_are_refused():
    assert indexer_topk_refusal(_config(_hf(use_index_cache=True))) == "the index cache"


# ── the scheduler ──────────────────────────────────────────────────────────


def _step(scheduler, seq, token, rows_by_name):
    """One forward: schedule it, then hand back `token` with its rows."""
    batch, _ = scheduler.schedule()
    output = ScheduledBatchOutput(
        req_ids=[seq.id],
        token_ids=[(token,)],
        num_rejected=None,
        num_bonus=None,
        draft_token_ids=None,
    )
    for name, rows in rows_by_name.items():
        output.token_rows[name] = (batch.row_slots, rows)
    return scheduler.postprocess(list(scheduler.running), output, batch=batch)


def test_a_finished_request_carries_its_selections_beside_its_routes(seq_factory):
    scheduler = Scheduler(
        MockConfig(
            enable_return_routed_experts=True,
            enable_return_indexer_topk=True,
            hf_config=_hf(),
        )
    )
    sp = SamplingParams(max_tokens=2, ignore_eos=True)
    seq = seq_factory([1, 2, 3, 4], sampling_params=sp)
    scheduler.add(seq)
    selected = _selection(5)
    routes = np.arange(5 * 4 * 2, dtype=np.uint8).reshape(5, 4, 2) % 8

    def rows(start, stop):
        return {
            "indexer_topk": selected[start:stop],
            "routed_experts": routes[start:stop],
        }

    assert _step(scheduler, seq, 10, rows(0, 4)) == []
    assert _step(scheduler, seq, 11, rows(4, 5)) == [seq]
    assert seq.indexer_topk.dtype == np.int32
    np.testing.assert_array_equal(seq.indexer_topk, selected)
    np.testing.assert_array_equal(seq.routed_experts, routes)


def test_a_preempted_request_returns_the_selections_its_output_was_sampled_with(
    seq_factory,
):
    scheduler = Scheduler(MockConfig(enable_return_indexer_topk=True, hf_config=_hf()))
    sp = SamplingParams(max_tokens=3, ignore_eos=True)
    seq = seq_factory([1, 2, 3, 4], sampling_params=sp)
    scheduler.add(seq)
    prefill, decode = _selection(4, seed=1), _selection(1, seed=2)
    _step(scheduler, seq, 10, {"indexer_topk": prefill})
    _step(scheduler, seq, 11, {"indexer_topk": decode})
    assert scheduler.preempt_running() == 1
    # The recompute refiles positions 0-5 with its own rows; only 5 is new.
    recompute = _selection(6, seed=3)
    assert _step(scheduler, seq, 12, {"indexer_topk": recompute}) == [seq]
    np.testing.assert_array_equal(
        seq.indexer_topk, np.concatenate([prefill, decode, recompute[5:6]])
    )
    assert not hasattr(seq, "routed_experts")
    assert scheduler._kept_rows == {}
