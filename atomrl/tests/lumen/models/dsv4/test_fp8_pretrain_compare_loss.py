# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The loss comparison of DSV4 pretraining runs (examples/dsv4/fp8_pretrain/compare_loss.py) on Megatron log lines."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parents[4]
_spec = importlib.util.spec_from_file_location(
    "_dsv4_compare_loss", REPO_ROOT / "lumen/examples/dsv4/fp8_pretrain/compare_loss.py"
)
compare_loss = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare_loss)
compare, parse_log = compare_loss.compare, compare_loss.parse_log


def _train_line(
    iteration: int,
    loss: float,
    grad_norm: float = 1.5,
    skipped: int = 0,
    extra: str = "",
) -> str:
    # Megatron's training_log format.
    s = f"[2026-11-16 10:00:00] iteration {iteration:8d}/{100:8d} |"
    s += f" consumed samples: {iteration * 256:12d} |"
    s += " elapsed time per iteration (ms): 51234.5 | throughput per GPU (TFLOP/s/GPU): 123.4 |"
    s += f" learning rate: {2.2e-4:.6E} | global batch size: {256:5d} |"
    s += f" lm loss: {loss:.6E} |{extra} loss scale: 1.0 | grad norm: {grad_norm:.3f} |"
    s += f" number of skipped iterations: {skipped:3d} | number of nan iterations: {0:3d} |"
    return s


def _extra(mtp: float, kl: float | None = None, coverage: float | None = None) -> str:
    s = f" mtp_1 loss: {mtp:.6E} |"
    if kl is not None:
        s += f" indexer kl: {kl:.6E} |"
    if coverage is not None:
        s += f" indexer top-k coverage: {coverage:.6E} |"
    return s


def _valid_line(iteration: int, loss: float, final: bool = False) -> str:
    prefix = (
        f"iteration {iteration} on validation set"
        if final
        else f"iteration {iteration}"
    )
    return f" validation loss at {prefix} | lm loss value: {loss:.6E} | lm loss PPL: {2.0:.6E} | "


def _write(path, lines):
    path.write_text("\n".join(["noise line", *lines, ""]))
    return path


def test_parse_log_reads_megatron_lines(tmp_path):
    log = _write(
        tmp_path / "a.log",
        [
            _train_line(1, 11.5, 3.25, extra=_extra(12.0, 0.5, 0.75)),
            _valid_line(10, 9.0),
            _valid_line(10, 8.0, final=True),
        ],
    )
    train, valid = parse_log(log)
    assert train[1]["lm loss"] == pytest.approx(11.5)
    assert train[1]["grad norm"] == pytest.approx(3.25)
    assert train[1]["learning rate"] == pytest.approx(2.2e-4)
    assert train[1]["mtp_1 loss"] == pytest.approx(12.0)
    assert train[1]["indexer kl"] == pytest.approx(0.5)
    assert train[1]["indexer top-k coverage"] == pytest.approx(0.75)
    assert valid == {10: pytest.approx(9.0)}


def test_compare_reports_mae_and_missing_steps(tmp_path):
    bf16 = _write(
        tmp_path / "bf16.log",
        [_train_line(i, 10.0 - i, extra=_extra(11.0 - i)) for i in (1, 2, 3)]
        + [_valid_line(2, 8.0)],
    )
    fp8 = _write(
        tmp_path / "fp8.log",
        [
            _train_line(1, 9.0, extra=_extra(10.5)),
            _train_line(2, 8.25, skipped=1, extra=_extra(9.0)),
            _valid_line(2, 8.5),
            _valid_line(2, 7.0, final=True),
        ],
    )
    s = compare([bf16, fp8], tmp_path / "out")
    assert s["train_steps_compared"] == 2
    assert s["train_steps_missing"] == [3]
    assert s["train_loss_mae"] == pytest.approx(0.125)
    assert s["train_loss_max_abs_diff"] == {
        "iteration": 2,
        "value": pytest.approx(0.25),
    }
    assert s["mtp_loss_mae"] == pytest.approx(0.25)
    assert s["valid_loss_mae"] == pytest.approx(0.5)
    assert s["skipped_or_nan_iterations"] == {"bf16": 0, "fp8": 1}
    assert s["runs"]["bf16"]["last"] == {
        "iteration": 3,
        "lm loss": pytest.approx(7.0),
        "mtp_1 loss": pytest.approx(8.0),
        "grad norm": pytest.approx(1.5),
    }
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert summary["train_steps_compared"] == 2
    with (tmp_path / "out/train.csv").open() as f:
        rows = list(csv.reader(f))
    assert rows[0][:7] == [
        "iteration",
        "bf16_loss",
        "fp8_loss",
        "loss_abs_diff",
        "bf16_mtp_1_loss",
        "fp8_mtp_1_loss",
        "mtp_1_loss_abs_diff",
    ]
    assert float(rows[2][6]) == pytest.approx(0.0)


def test_compare_uses_the_labels(tmp_path):
    dense = _write(tmp_path / "dense.log", [_train_line(1, 3.0, extra=_extra(3.5))])
    sparse = _write(
        tmp_path / "sparse.log", [_train_line(1, 3.5, extra=_extra(3.5, 0.2))]
    )
    s = compare([dense, sparse], tmp_path / "out", ["dense", "sparse"])
    assert s["skipped_or_nan_iterations"] == {"dense": 0, "sparse": 0}
    header = (tmp_path / "out/train.csv").read_text().splitlines()[0].split(",")
    assert header[:3] == ["iteration", "dense_loss", "sparse_loss"]
    assert {"dense_indexer_kl", "sparse_indexer_kl"} <= set(header)


def test_summarize_one_run(tmp_path):
    warmup = _write(
        tmp_path / "warmup.log",
        [
            _train_line(1, 3.0, extra=_extra(3.5, 0.9, 0.4)),
            _train_line(2, 3.0, extra=_extra(3.5, 0.6, 0.6)),
            _valid_line(2, 3.1),
        ],
    )
    s = compare([warmup], tmp_path / "out", ["warmup"])
    run = s["runs"]["warmup"]
    assert (run["first"]["indexer kl"], run["last"]["indexer kl"]) == (
        pytest.approx(0.9),
        pytest.approx(0.6),
    )
    assert run["last"]["indexer top-k coverage"] == pytest.approx(0.6)
    assert run["valid_loss"] == {"2": pytest.approx(3.1)}
    assert "train_loss_mae" not in s
    assert (tmp_path / "out/valid.csv").read_text().splitlines() == [
        "iteration,warmup_loss",
        "2,3.1",
    ]


def test_compare_needs_a_common_step(tmp_path):
    bf16 = _write(tmp_path / "bf16.log", [_train_line(1, 10.0)])
    fp8 = _write(tmp_path / "fp8.log", [_train_line(2, 10.0)])
    with pytest.raises(ValueError, match="no iteration"):
        compare([bf16, fp8], tmp_path / "out")
    with pytest.raises(ValueError, match="one label per log"):
        compare([bf16, fp8], tmp_path / "out", ["only"])
