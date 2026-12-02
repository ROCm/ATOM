# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Clock offsets, stage annotations, launch patches and the id columns."""

from __future__ import annotations

import sys
import types

import pytest
from atomrl.insight.api import markers
from atomrl.insight.api.identity import ID_COLUMNS, drop_id_columns
from atomrl.insight.api.launch import EMPTY_PATCH, LaunchPatch, apply_patch
from atomrl.insight.api.observer import NULL_OBSERVER, Observer
from atomrl.insight.core.clock import (
    OffsetEstimate,
    OffsetTimeline,
    calibrate,
    estimate_offset,
)


def test_offset_estimate() -> None:
    estimate = estimate_offset(sent_ns=1_000, remote_ns=1_600, received_ns=1_200)
    assert (estimate.offset_ns, estimate.uncertainty_ns, estimate.local_wall_ns) == (
        500,
        100,
        1_100,
    )
    with pytest.raises(ValueError):
        estimate_offset(10, 0, 5)


def test_calibration_keeps_the_tightest_probe() -> None:
    clock = iter([0, 100, 1_000, 1_010, 2_000, 2_400]).__next__
    remote = iter([10_050, 11_005, 12_200]).__next__
    best = calibrate(remote, probes=3, clock=clock)
    assert best.uncertainty_ns == 5 and best.offset_ns == 11_005 - 1_005


def test_offsets_are_interpolated_between_calibrations() -> None:
    timeline = OffsetTimeline([OffsetEstimate(100, 10, 1_000)])
    timeline.add(OffsetEstimate(300, 30, 3_000))
    assert timeline.at(2_000) == OffsetEstimate(200, 30, 2_000)
    assert timeline.at(0).offset_ns == 100 and timeline.at(9_000).offset_ns == 300
    assert OffsetTimeline().at(5) is None


def test_null_observer_satisfies_the_protocol() -> None:
    assert isinstance(NULL_OBSERVER, Observer) and NULL_OBSERVER.enabled is False
    NULL_OBSERVER.emit("step", step=1, loss=1.0)
    NULL_OBSERVER.record_span("rl.stage.gen", 0, 1)
    NULL_OBSERVER.mark_stage("rl.stage.gen")


class RecordingBackend:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def push(self, name: str) -> None:
        self.calls.append(f"push {name}")

    def pop(self) -> None:
        self.calls.append("pop")


@pytest.fixture
def backend(monkeypatch):
    recorder = RecordingBackend()
    module = types.ModuleType("insight_test_annotations")
    module.create_backend = lambda: recorder
    monkeypatch.setitem(sys.modules, "insight_test_annotations", module)
    monkeypatch.setenv(markers.ANNOTATIONS_ENV, "insight_test_annotations")
    markers.reset_backend()
    yield recorder
    markers.reset_backend()


def test_stage_marker_without_a_backend_is_a_plain_call(monkeypatch) -> None:
    monkeypatch.delenv(markers.ANNOTATIONS_ENV, raising=False)
    markers.reset_backend()

    @markers.stage_marker("rl.stage.update_actor")
    def update(x: int) -> int:
        """Docstring kept."""
        return x + 1

    assert update(1) == 2 and update.__doc__ == "Docstring kept."
    markers.reset_backend()


def test_stage_marker_brackets_the_call_even_when_it_raises(backend) -> None:
    @markers.stage_marker("rl.stage.update_actor")
    def update(fail: bool) -> str:
        if fail:
            raise RuntimeError("boom")
        return "ok"

    assert update(False) == "ok"
    with pytest.raises(RuntimeError):
        update(True)
    assert backend.calls == ["push rl.stage.update_actor", "pop"] * 2


def test_a_broken_backend_disables_annotations(monkeypatch) -> None:
    monkeypatch.setenv(markers.ANNOTATIONS_ENV, "no.such.annotation.module")
    markers.reset_backend()

    @markers.stage_marker("rl.stage.ref")
    def ref() -> int:
        return 7

    assert ref() == 7
    markers.reset_backend()


def test_apply_patch_merges_without_mutating_the_input() -> None:
    original = {"env_vars": {"A": "1"}, "working_dir": "."}
    patch = LaunchPatch(env={"B": "2"}, env_prepend={"LD_PRELOAD": "/lib/x.so"})
    merged = apply_patch(original, patch)
    assert merged["env_vars"] == {
        "A": "1",
        "B": "2",
        "LD_PRELOAD": "/lib/x.so:${LD_PRELOAD}",
    }
    assert original == {"env_vars": {"A": "1"}, "working_dir": "."}
    assert apply_patch(None, EMPTY_PATCH) == {}


def test_id_columns_are_dropped() -> None:
    ragged = {"rollout_routing": [1], **{column: [0] for column in ID_COLUMNS}}
    drop_id_columns(ragged)
    assert ragged == {"rollout_routing": [1]}
