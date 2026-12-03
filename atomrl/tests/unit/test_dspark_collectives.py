# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""How the DSpark streaming loop splits rows and pools across draft ranks."""

from __future__ import annotations

import math
import random

import pytest
import torch
from atomrl.trainer.spec_distill_trainer import (
    SpecDistillTrainer,
    _balanced_disagg_rows,
    _pack_metric_totals,
    _unpack_metric_means,
)

LENGTHS = [100, 90, 20, 10, 80, 70, 60, 5, 95, 50, 40, 30]


def _assign(lengths: list[int], world_size: int) -> list[list[int]]:
    return [
        _balanced_disagg_rows(lengths, world_size=world_size, rank=rank)
        for rank in range(world_size)
    ]


def _loads(lengths: list[int], assignments: list[list[int]]) -> list[int]:
    return [sum(lengths[row] for row in rows) for rows in assignments]


def test_balanced_rows_keep_every_denominator_group():
    assignments = _assign(LENGTHS, 4)

    assert assignments == _assign(LENGTHS, 4)
    assert sorted(row for rows in assignments for row in rows) == list(range(12))
    # Micro-batch i of every rank comes from the rows i*W .. i*W+W-1 that the
    # stride would have given it, so each micro-batch's loss denominator pools
    # the same rows.
    for group in range(3):
        assert {rows[group] for rows in assignments} == set(
            range(group * 4, group * 4 + 4)
        )


def test_balanced_rows_even_out_tokens_across_ranks():
    balanced = _loads(LENGTHS, _assign(LENGTHS, 4))
    strided = [sum(LENGTHS[rank::4]) for rank in range(4)]

    assert max(balanced) - min(balanced) < max(strided) - min(strided)


@pytest.mark.parametrize("seed", range(5))
def test_balanced_ranks_differ_by_at_most_the_longest_row(seed):
    rng = random.Random(seed)
    world_size = rng.choice([2, 4, 8])
    lengths = [rng.randint(1, 8192) for _ in range(world_size * rng.randint(1, 6))]

    assignments = _assign(lengths, world_size)
    loads = _loads(lengths, assignments)

    assert sorted(row for rows in assignments for row in rows) == list(
        range(len(lengths))
    )
    assert max(loads) - min(loads) <= max(lengths)


def test_balanced_rows_refuse_a_batch_the_ranks_do_not_divide():
    with pytest.raises(ValueError, match="divisible"):
        _balanced_disagg_rows(LENGTHS, world_size=5, rank=0)


@pytest.mark.parametrize("rank", [-1, 4])
def test_balanced_rows_refuse_a_rank_outside_the_world(rank):
    with pytest.raises(ValueError, match="outside"):
        _balanced_disagg_rows(LENGTHS, world_size=4, rank=rank)


def _distributed_trainer() -> SpecDistillTrainer:
    trainer = object.__new__(SpecDistillTrainer)
    trainer._is_distributed = True
    trainer._device = torch.device("cpu")
    return trainer


def test_loss_denominators_are_summed_in_one_collective(monkeypatch):
    trainer = _distributed_trainer()
    local = [torch.tensor(float(index)) for index in range(16)]
    peer = torch.arange(100.0, 116.0)
    calls = []

    def fake_all_reduce(values, op):
        calls.append((values.clone(), op))
        values.add_(peer)

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)

    result = trainer._sum_loss_denominators(local)

    assert len(calls) == 1
    assert calls[0][1] == torch.distributed.ReduceOp.SUM
    torch.testing.assert_close(calls[0][0], torch.arange(16.0))
    torch.testing.assert_close(result, torch.arange(16.0) + peer)
    torch.testing.assert_close(torch.stack(local), torch.arange(16.0))


def test_packed_metrics_match_per_key_averaging():
    rank0 = _pack_metric_totals({"loss": 3.0, "lr": 0.1}, {"loss": 2.0, "lr": 1.0})
    rank1 = _pack_metric_totals({"loss": 5.0, "lr": 0.1}, {"loss": 2.0, "lr": 1.0})

    assert rank0[0] == rank1[0] == ["loss", "lr"]
    assert rank0[1].dtype == torch.float64
    assert _unpack_metric_means(rank0[0], rank0[1] + rank1[1]) == {
        "loss": 2.0,
        "lr": 0.1,
    }


def test_a_key_one_rank_saw_as_nan_keeps_its_place():
    rank0 = _pack_metric_totals({"acc": 0.0, "loss": 4.0}, {"acc": 0.0, "loss": 2.0})
    rank1 = _pack_metric_totals({"acc": 1.5, "loss": 2.0}, {"acc": 2.0, "loss": 2.0})

    assert rank0[0] == rank1[0] == ["acc", "loss"]
    assert _unpack_metric_means(rank0[0], rank0[1] + rank1[1]) == {
        "acc": 0.75,
        "loss": 1.5,
    }


def test_a_key_no_rank_saw_is_nan():
    keys, packed = _pack_metric_totals({"acc": 0.0}, {"acc": 0.0})

    assert math.isnan(_unpack_metric_means(keys, packed)["acc"])


def test_metrics_are_averaged_in_one_collective(monkeypatch):
    trainer = _distributed_trainer()
    _, peer = _pack_metric_totals({"loss": 5.0, "lr": 0.1}, {"loss": 2.0, "lr": 1.0})
    calls = []

    def fake_all_reduce(values, op):
        calls.append(op)
        values.add_(peer)

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)

    means = trainer._average_metrics_across_ranks(
        {"loss": 3.0, "lr": 0.1}, {"loss": 2.0, "lr": 1.0}
    )

    assert calls == [torch.distributed.ReduceOp.SUM]
    assert means == {"loss": 2.0, "lr": 0.1}


def test_metrics_of_one_process_are_averaged_without_a_collective(monkeypatch):
    trainer = _distributed_trainer()
    trainer._is_distributed = False
    monkeypatch.setattr(torch.distributed, "all_reduce", pytest.fail)

    assert trainer._average_metrics_across_ranks(
        {"loss": 3.0, "nan": 0.0}, {"loss": 2.0, "nan": 0.0}
    ) == pytest.approx({"loss": 1.5, "nan": math.nan}, nan_ok=True)
