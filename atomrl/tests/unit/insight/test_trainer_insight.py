# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The trainer's Insight helpers: ids, token counts and the batch event."""

from __future__ import annotations

import pytest
import torch
from atomrl.core.config import AtomRLConfig
from atomrl.core.protocol import DataProto
from atomrl.insight.api.identity import (
    GROUP_ID_COLUMN,
    RESPONSE_ID_COLUMN,
    drop_id_columns,
)
from atomrl.trainer import rl_trainer
from atomrl.trainer.rl_trainer import RLTrainer


def _left_padded(
    lengths: list[tuple[int, int]], width: int = 10
) -> tuple[torch.Tensor, list[int]]:
    """A mask of rows with ``(prompt, response)`` lengths, left-padded."""
    mask = torch.zeros(len(lengths), width, dtype=torch.long)
    for row, (prompt, response) in enumerate(lengths):
        mask[row, width - prompt - response :] = 1
    return mask, [prompt for prompt, _ in lengths]


def test_response_tokens_match_the_response_mask() -> None:
    mask, prompts = _left_padded([(3, 4), (2, 1), (5, 5), (1, 0)])
    trainer = object.__new__(RLTrainer)
    trainer.config = AtomRLConfig()
    expected = trainer._build_response_mask(torch.zeros_like(mask), mask, prompts).sum(
        dim=1
    )
    assert (
        rl_trainer._response_tokens_per_row(mask, prompts)
        == expected.tolist()
        == [4, 1, 5, 0]
    )
    assert rl_trainer._response_tokens_per_row(mask, torch.tensor(prompts)) == [
        4,
        1,
        5,
        0,
    ]


def test_ids_number_groups_and_responses() -> None:
    ids = rl_trainer._insight_ids(10, rows=6, per_group=3)
    assert ids[GROUP_ID_COLUMN] == [10, 10, 10, 11, 11, 11]
    assert ids[RESPONSE_ID_COLUMN] == [0, 1, 2, 0, 1, 2]


def test_length_histogram_buckets() -> None:
    edges = rl_trainer._INSIGHT_LENGTH_EDGES
    histogram = rl_trainer._length_histogram([1, 64, 65, edges[-1], edges[-1] + 1])
    assert histogram["edges"] == list(edges)
    counts = histogram["counts"]
    assert counts[0] == 2 and counts[1] == 1 and counts[-2] == 1 and counts[-1] == 1
    assert sum(counts) == 5


def _batch(order: list[int]) -> DataProto:
    # Two groups of two rows; group 7 admits 3 + 2 tokens, group 9 admits 1 + 0.
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]])
    batch = DataProto(
        tensors={"response_mask": mask, "input_ids": torch.arange(4).unsqueeze(1)},
        meta={"response_lengths": [4, 2, 1, 1]},
        ragged={GROUP_ID_COLUMN: [7, 7, 9, 9], RESPONSE_ID_COLUMN: [0, 1, 0, 1]},
    )
    batch.reorder(order)
    batch.meta["response_lengths"] = [[4, 2, 1, 1][i] for i in order]
    return batch


def test_batch_event_folds_rows_into_groups_whatever_the_order(recorder) -> None:
    trainer = object.__new__(RLTrainer)
    trainer.observer = recorder
    for order in ([0, 1, 2, 3], [3, 1, 2, 0]):
        trainer._insight_batch_event(5, _batch(order), [2, 2, 2, 2], None)
    first, second = recorder.of("batch")
    for event in (first, second):
        by_group = dict(
            zip(
                event["group_ids"],
                zip(event["group_response_tokens"], event["group_admitted_tokens"]),
            )
        )
        assert by_group == {7: (6, 5), 9: (2, 1)}
        assert event["admitted_tokens"] == 6 and event["response_tokens"] == 8
        assert event["prompt_tokens"] == 8 and event["batch_id"] == 5
    trainer._insight_batch_event(
        6, _batch([0, 1, 2, 3]), [2, 2, 2, 2], {"async/staleness": 1.0}
    )
    assert recorder.of("batch")[-1]["generation_version"] == 5


def test_batch_event_without_ids_reports_totals(recorder) -> None:
    trainer = object.__new__(RLTrainer)
    trainer.observer = recorder
    batch = _batch([0, 1, 2, 3])
    drop_id_columns(batch.ragged)
    trainer._insight_batch_event(0, batch, [1, 1, 1, 1], None)
    event = recorder.of("batch")[0]
    assert "group_ids" not in event and event["admitted_tokens"] == 6


@pytest.mark.parametrize("lengths", [None, [4, 2]])
def test_unknown_response_lengths_are_none_not_zero(recorder, lengths) -> None:
    trainer = object.__new__(RLTrainer)
    trainer.observer = recorder
    batch = _batch([0, 1, 2, 3])
    if lengths is None:
        del batch.meta["response_lengths"]
    else:
        batch.meta["response_lengths"] = lengths  # doesn't match the 4 rows
    trainer._insight_batch_event(0, batch, [1, 1, 1, 1], None)
    event = recorder.of("batch")[0]
    assert event["response_tokens"] is None and event["lengths"] is None
    assert event["group_response_tokens"] is None
    assert dict(zip(event["group_ids"], event["group_admitted_tokens"])) == {7: 5, 9: 1}


def test_id_columns_survive_dataproto_operations() -> None:
    batch = _batch([0, 1, 2, 3])
    picked = batch.select_idxs([3, 0])
    assert picked.ragged[GROUP_ID_COLUMN] == [9, 7] and picked.ragged[
        RESPONSE_ID_COLUMN
    ] == [1, 0]
    halves = batch.split(2)
    assert [h.ragged[GROUP_ID_COLUMN] for h in halves] == [[7, 7], [9, 9]]
    assert DataProto.concat(halves[::-1]).ragged[GROUP_ID_COLUMN] == [9, 9, 7, 7]
    assert DataProto.merge(halves).ragged[GROUP_ID_COLUMN] == [7, 7, 9, 9]
    batch.reorder([2, 0, 3, 1])
    assert batch.ragged[GROUP_ID_COLUMN] == [9, 7, 9, 7]
    assert batch.tensors["input_ids"].squeeze(1).tolist() == [2, 0, 3, 1]


def test_spans_are_recorded_from_existing_timers(recorder) -> None:
    trainer = object.__new__(RLTrainer)
    trainer.observer = recorder
    trainer._insight_span("rl.stage.ref", 100.0, 0.5, 3, extra=1)
    name, start, end, step, attrs = recorder.spans[0]
    assert (name, start, end, step, attrs) == (
        "rl.stage.ref",
        100_000_000_000,
        100_500_000_000,
        3,
        {"extra": 1},
    )
    trainer.observer = rl_trainer.NULL_OBSERVER
    trainer._insight_span("rl.stage.ref", 0.0, 1.0, 4)
    assert len(recorder.spans) == 1
