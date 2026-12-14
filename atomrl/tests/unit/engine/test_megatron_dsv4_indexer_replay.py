# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU-only tests of DSV4 indexer replay in the pipeline-parallel engine paths.

The update attends to the compressed rows that the old log-prob forward of the same
sample selected, or both attend to the rows the rollout selected. A stand-in C4 layer
asks ``IndexerReplay`` the way DSV4's attention does, and a stand-in schedule runs the
forwards and their recomputations.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from atomrl.core.protocol import DataProto
from atomrl.engine.training import megatron_engine
from atomrl.engine.training.megatron_engine import MegatronEngine

LAYER = 7
RATIO = 4
REPLAY_MODULE = "atomrl.lumen.models.dsv4.megatron.indexer_replay"


@pytest.fixture
def replay(monkeypatch):
    """Lumen's ``IndexerReplay``, loaded without the GPU kernels its package imports."""
    path = Path(megatron_engine.__file__).parents[2] / "lumen" / "models" / "dsv4"
    spec = importlib.util.spec_from_file_location(
        REPLAY_MODULE, path / "megatron" / "indexer_replay.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, REPLAY_MODULE, module)
    return module.IndexerReplay


class _C4Layer:
    """The model of these tests: one C4 layer, which selects other rows at each run."""

    def __init__(self, replay) -> None:
        self.replay = replay
        self.training = False
        self.selections = 0
        self.attended: list[torch.Tensor] = []
        self.first_runs: list[torch.Tensor] = []

    def eval(self) -> None:
        self.training = False
        self.first_runs = []

    def train(self) -> None:
        self.training = True
        self.first_runs = []

    def zero_grad_buffer(self) -> None:
        pass

    def _run(self, input_ids: torch.Tensor) -> None:
        shape = (1, input_ids.shape[1])
        rows = self.replay.reuse(LAYER, self.training, shape, input_ids.device)
        if rows is None:
            self.selections += 1
            rows = torch.full((*shape, 2), self.selections, dtype=torch.int32)
            self.replay.keep(LAYER, self.training, rows)
        self.attended.append(rows)

    def __call__(self, *, input_ids, position_ids, attention_mask):
        self._run(input_ids)
        self.first_runs.append(input_ids)
        return torch.zeros(1)

    def recompute(self) -> None:
        with torch.enable_grad():
            for input_ids in self.first_runs:
                self._run(input_ids)
        self.first_runs = []


def _engine(monkeypatch, replay, *, on=True, recompute=True, rollout=False):
    """An engine whose schedule runs each forward and then, in forward order, the
    recomputation of a checkpointed layer."""
    layer = _C4Layer(replay)

    def schedule(
        *, forward_step_func, data_iterator, model, num_microbatches, forward_only, **_
    ):
        for _ in range(num_microbatches):
            with torch.no_grad():
                forward_step_func(data_iterator, model[0])
        if not forward_only and recompute:
            model[0].recompute()

    parallel_state = types.ModuleType("megatron.core.parallel_state")
    parallel_state.is_pipeline_last_stage = lambda: False
    schedules = types.ModuleType("megatron.core.pipeline_parallel.schedules")
    schedules.get_forward_backward_func = lambda: schedule
    core = types.ModuleType("megatron.core")
    core.parallel_state = parallel_state
    monkeypatch.setitem(sys.modules, "megatron", types.ModuleType("megatron"))
    monkeypatch.setitem(sys.modules, "megatron.core", core)
    monkeypatch.setitem(sys.modules, "megatron.core.parallel_state", parallel_state)
    monkeypatch.setitem(
        sys.modules, "megatron.core.pipeline_parallel.schedules", schedules
    )

    original_to = torch.Tensor.to

    def cpu_cuda_to(tensor, *args, **kwargs):
        if args and args[0] == "cuda":
            return tensor
        return original_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", cpu_cuda_to)

    engine = MegatronEngine.__new__(MegatronEngine)
    engine._indexer_replay = on
    engine._rollout_indexer_replay = rollout
    engine._r3_enabled = False
    engine._pp_size = 4
    engine._tp_size = 1
    engine._input_sequence_alignment = RATIO
    engine._tfcfg = SimpleNamespace(timers=None)
    engine.module = layer
    engine._ddp = layer
    engine.optimizer = SimpleNamespace(zero_grad=lambda: None)
    engine._optimizer_step = lambda: 0.0
    engine._sched_step = lambda: 0.0
    return engine, layer


def _samples(*rows: list[int]) -> torch.Tensor:
    return torch.tensor(rows, dtype=torch.long)


def _old_log_probs(engine, input_ids, *, record=True, ragged=None) -> None:
    meta = {"record_indexer_topk": True} if record else {}
    batch = DataProto(tensors={"input_ids": input_ids}, meta=meta, ragged=ragged)
    engine._engine_compute_log_probs_pp(
        input_ids, torch.ones_like(input_ids), input_ids.shape[1], False, 1.0, batch
    )


def _update(engine, input_ids, *, ragged=None) -> None:
    batch = DataProto(tensors={"input_ids": input_ids}, ragged=ragged)
    engine._engine_update_policy_pp(
        batch,
        input_ids,
        torch.ones_like(input_ids),
        input_ids.shape[0],
        input_ids.shape[1],
        "grpo",
        1.0,
        None,
        1,
        lambda _key, default: default,
        batch.tensors,
        "token-mean",
        input_ids.shape[0],
    )


FIRST = [3, 4, 5, 6, 7, 8, 9, 10]
SECOND = [11, 12, 13, 14, 15, 16, 17, 18]


def test_update_takes_the_rows_of_the_old_log_prob_pass(monkeypatch, replay):
    engine, layer = _engine(monkeypatch, replay)

    _old_log_probs(engine, _samples(FIRST, SECOND))
    first, second = layer.attended
    assert not torch.equal(first, second)
    layer.attended = []

    # The update gives this rank the samples in another row order.
    _update(engine, _samples(SECOND, FIRST))

    # Two forwards, then their recomputations.
    assert len(layer.attended) == 4
    for attended in (layer.attended[:2], layer.attended[2:]):
        assert torch.equal(attended[0], second)
        assert torch.equal(attended[1], first)
    assert layer.selections == 2
    replay.check_recomputed()


@pytest.mark.parametrize(
    ("on", "record"), [(True, False), (False, True)], ids=["not-asked", "replay-off"]
)
def test_other_log_prob_passes_keep_no_rows(monkeypatch, replay, on, record):
    engine, _ = _engine(monkeypatch, replay, on=on)

    _old_log_probs(engine, _samples(FIRST), record=record)

    assert replay._records == {}


def test_reference_pass_leaves_the_rows_of_the_old_log_prob_pass(monkeypatch, replay):
    engine, layer = _engine(monkeypatch, replay)
    _old_log_probs(engine, _samples(FIRST))
    recorded = layer.attended[0]

    _old_log_probs(engine, _samples(FIRST), record=False)
    layer.attended = []
    _update(engine, _samples(FIRST))

    assert torch.equal(layer.attended[0], recorded)


def test_old_log_prob_pass_drops_the_rows_of_the_step_before(monkeypatch, replay):
    engine, _ = _engine(monkeypatch, replay)
    _old_log_probs(engine, _samples(FIRST))
    _old_log_probs(engine, _samples(SECOND))

    with pytest.raises(RuntimeError, match="no rows of the old log-prob forward"):
        _update(engine, _samples(FIRST))
    # A failed update leaves nothing for the recomputations of the next one.
    replay.check_recomputed()


def test_update_fails_when_a_forward_is_left_without_its_recomputation(
    monkeypatch, replay
):
    engine, _ = _engine(monkeypatch, replay, recompute=False)
    _old_log_probs(engine, _samples(FIRST))

    with pytest.raises(RuntimeError, match="without their recomputation"):
        _update(engine, _samples(FIRST))
    replay.check_recomputed()


# ------------------------------------------------------------ the rollout's rows

TOP_K = 2


def _rollout_rows(length: int, seed: int) -> np.ndarray:
    """What a rollout's C4 layer returns for a sample: per token but the last, the
    rows it selected among the ``(t + 1) // 4`` it sees, then -1."""
    rng = np.random.default_rng(seed)
    rows = np.full((length - 1, TOP_K), -1, dtype=np.int32)
    for t in range(length - 1):
        visible = (t + 1) // RATIO
        picked = rng.permutation(visible)[:TOP_K]
        rows[t, : len(picked)] = picked
    return rows


def _as_run(rows: np.ndarray, padded_length: int) -> torch.Tensor:
    """The rows the forward of a sample attends to: no row for its last token."""
    run = torch.full((1, padded_length, TOP_K), -1, dtype=torch.int32)
    run[0, : len(rows)] = torch.from_numpy(rows)
    return run


LONG_FIRST = list(range(3, 19))
LONG_SECOND = list(range(23, 39))


def test_both_passes_take_the_rows_of_the_rollout(monkeypatch, replay):
    engine, layer = _engine(monkeypatch, replay, rollout=True)
    first, second = _rollout_rows(16, seed=1), _rollout_rows(16, seed=2)
    assert not np.array_equal(first, second)

    _old_log_probs(
        engine,
        _samples(LONG_FIRST, LONG_SECOND),
        record=False,
        ragged={"rollout_indexer_topk": [{LAYER: first}, {LAYER: second}]},
    )
    assert torch.equal(layer.attended[0], _as_run(first, 16))
    assert torch.equal(layer.attended[1], _as_run(second, 16))
    layer.attended = []

    _update(
        engine,
        _samples(LONG_SECOND, LONG_FIRST),
        ragged={"rollout_indexer_topk": [{LAYER: second}, {LAYER: first}]},
    )
    # Two forwards, then their recomputations.
    for attended in (layer.attended[:2], layer.attended[2:]):
        assert torch.equal(attended[0], _as_run(second, 16))
        assert torch.equal(attended[1], _as_run(first, 16))
    assert layer.selections == 0
    assert replay._records == {}
    replay.check_recomputed()


def test_a_shorter_sample_takes_no_row_past_its_tokens(monkeypatch, replay):
    engine, layer = _engine(monkeypatch, replay, rollout=True)
    rows = _rollout_rows(10, seed=3)
    input_ids = _samples(LONG_FIRST[:10])

    _old_log_probs(
        engine,
        input_ids,
        record=False,
        ragged={"rollout_indexer_topk": [{LAYER: rows}]},
    )
    # Ten tokens run as twelve positions (the schedule's alignment).
    assert torch.equal(layer.attended[0], _as_run(rows, 12))


def test_a_pass_without_the_rollouts_rows_selects_its_own(monkeypatch, replay):
    """The reference pass: the trainer sends it no rows."""
    engine, layer = _engine(monkeypatch, replay, rollout=True)

    _old_log_probs(engine, _samples(LONG_FIRST), record=False)

    assert layer.selections == 1
    assert replay._records == {}


def test_an_update_without_the_rollouts_rows_fails(monkeypatch, replay):
    engine, _ = _engine(monkeypatch, replay, rollout=True)

    with pytest.raises(RuntimeError, match="carries no rollout_indexer_topk"):
        _update(engine, _samples(LONG_FIRST))


def test_a_layer_the_rollout_returned_no_rows_for_fails(monkeypatch, replay):
    engine, _ = _engine(monkeypatch, replay, rollout=True)
    rows = _rollout_rows(16, seed=1)

    with pytest.raises(RuntimeError, match=f"C4 layer {LAYER} was handed no rows"):
        _update(
            engine,
            _samples(LONG_FIRST),
            ragged={"rollout_indexer_topk": [{LAYER + 1: rows}]},
        )
    replay.check_recomputed()


def test_rows_of_another_sample_length_are_refused(monkeypatch, replay):
    engine, _ = _engine(monkeypatch, replay, rollout=True)
    rows = _rollout_rows(12, seed=1)

    with pytest.raises(RuntimeError, match=r"a sample of 16 tokens has \[15, k\]"):
        _update(
            engine,
            _samples(LONG_FIRST),
            ragged={"rollout_indexer_topk": [{LAYER: rows}]},
        )


@pytest.mark.parametrize("fault", ["too few", "unseen"])
def test_rows_that_are_not_each_tokens_selection_are_refused(
    monkeypatch, replay, fault
):
    engine, _ = _engine(monkeypatch, replay, rollout=True)
    rows = _rollout_rows(16, seed=1)
    if fault == "too few":
        rows[14, 1] = -1  # sees three rows, selected one
    else:
        rows[4, 0] = 2  # token 4 sees row 0 alone

    with pytest.raises(RuntimeError, match=r"min\(\(t \+ 1\) // 4, 2\) selections"):
        _update(
            engine,
            _samples(LONG_FIRST),
            ragged={"rollout_indexer_topk": [{LAYER: rows}]},
        )
