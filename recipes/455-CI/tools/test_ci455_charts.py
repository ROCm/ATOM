"""Tests for the 455-CI chart renderers (ci455_charts.py)."""

import struct

from ci455_charts import (
    accuracy_shots,
    axis_range,
    render_accuracy,
    render_perf_trends,
    shots_by_run,
)
from ci455_data import AccuracyPoint


def png_size(path):
    with open(path, "rb") as f:
        head = f.read(24)
    assert head[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", head[16:24])


def test_axis_range_covers_the_data_with_headroom_on_whole_ticks():
    for values, from_zero in (
        ([45.0, 170.0], False),
        ([120.0, 950.0], True),
        ([7.5, 7.5], False),
    ):
        lo, hi, step = axis_range(values, from_zero=from_zero)
        assert isinstance(step, int) and step > 0
        assert lo % step == 0 and hi % step == 0
        assert lo <= min(values) and hi > max(values)
        assert 2 <= (hi - lo) // step <= 8
        if from_zero:
            assert lo == 0


def test_render_perf_trends_writes_a_2640px_wide_png(tmp_path):
    out = tmp_path / "perf-endpoint.png"
    trend = [("2026-10-31", 400.0), ("2026-11-07", None), ("2026-11-14", 410.0)]
    render_perf_trends(
        [
            ("Kimi-K3 (2.8T) · c4", [("2026-11-14", 60.0)]),
            ("Kimi-K3 (2.8T) · c64", trend),
            ("DeepSeek R1 · c4", []),
            ("DeepSeek R1 · c64", [("2026-11-14", None)]),
        ],
        str(out),
        "MLPerf Endpoint",
    )
    assert png_size(out)[0] == 2640


def test_render_accuracy_writes_a_2640px_wide_png(tmp_path):
    out = tmp_path / "accuracy-endpoint.png"
    hist = [
        AccuracyPoint("2026-10-31", 0.951, 0.943),
        AccuracyPoint("2026-11-07", None, None),
        AccuracyPoint("2026-11-14", 0.957, 0.949),
    ]
    render_accuracy(
        [("Kimi-K3 (2.8T)", hist), ("DeepSeek R1", [])],
        str(out),
        "MLPerf Endpoint",
        baselines={"Kimi-K3 (2.8T)": 0.95},
    )
    assert png_size(out)[0] == 2640


def test_one_few_shot_count_keeps_the_ci_setup_text_and_no_panel_label():
    hist = [
        AccuracyPoint("2026-11-07", 0.95, 0.94, "3"),
        AccuracyPoint("2026-11-14", 0.95, 0.94, "3"),
    ]
    assert accuracy_shots([("A", hist), ("B", hist)]) == (
        "3-shot",
        "lm_eval gsm8k, 3-shot, against the served model (the ATOM CI setup).",
    )
    assert shots_by_run(hist) == ""


def test_one_count_other_than_3_is_not_called_the_ci_setup():
    hist = [AccuracyPoint("2026-12-09", 0.97, 0.97, "5")]
    assert accuracy_shots([("A", hist)]) == (
        "5-shot",
        "lm_eval gsm8k, 5-shot, against the served model.",
    )


def test_mixed_few_shot_counts_are_per_run_and_a_switch_is_dated_on_its_panel():
    switched = [
        AccuracyPoint("2026-11-28", 0.92, 0.92, "3"),
        AccuracyPoint("2026-12-05", 0.92, 0.92, "3"),
        AccuracyPoint("2026-12-09", 0.97, 0.97, "5"),
        AccuracyPoint("2026-12-12", None, None, "5"),
        AccuracyPoint("2026-12-19", 0.97, 0.97, "5"),
    ]
    steady = [AccuracyPoint("2026-12-19", 0.95, 0.94, "3")]
    assert accuracy_shots([("A", switched), ("B", steady)]) == (
        "3- and 5-shot (per run, accuracy.csv num_fewshot)",
        "lm_eval gsm8k, 3- and 5-shot (per run, accuracy.csv num_fewshot), against the served model.",
    )
    assert shots_by_run(switched) == "3-shot to 12-05 · 5-shot from 12-09"
    assert shots_by_run(switched[:2] + switched[2:3] + switched[:1]) == (
        "3-shot to 12-05 · 5-shot 12-09 to 12-09 · 3-shot from 11-28"
    )
    assert shots_by_run(steady) == ""


def test_runs_without_a_count_say_few_shot():
    hist = [AccuracyPoint("2026-11-14", 0.95, 0.94)]
    assert accuracy_shots([("A", hist)])[0] == "few-shot"
    assert shots_by_run(hist) == ""
