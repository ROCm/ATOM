# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Pass and fail rules of tools/magi2/judge.py."""

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2] / "tools/magi2"))
from judge import LIMITS, judge

CLIP = {
    "finite": True,
    "brightness": 100.0,
    "contrast": 50.0,
    "sharpness": 8.0,
    "motion": 3.0,
    "frozen": 0.0,
    "jump": 2.0,
    "loudness": 0.05,
    "peak": 0.4,
    "silent": 0.0,
}
REF = {
    "numbers": {k: {"video": 0.0, "audio": 0.0} for k in LIMITS["numbers"]},
    "text": 0.0,
    "layers": [0.0] * 40,
    "node": "n1",
    "speed": {
        "step_s": 9.8,
        "total_s": 160.0,
        "peak_gib": 193.0,
        "gpu_ms": [160.0] * 8,
    },
    "clips": {"cat": dict(CLIP), "text": dict(CLIP)},
}


def failed(change, **kw):
    new = copy.deepcopy(REF)
    change(new)
    return [n for ok, n, _ in judge(REF, new, **kw) if ok is False]


def test_same_run_passes():
    assert failed(lambda n: None) == []


def test_each_fault_fails_its_own_row():
    for change, row in (
        (lambda n: n["numbers"]["5"].update(video=0.5), "step 5 video"),
        (lambda n: n["numbers"]["0"].update(audio=float("nan")), "step 0 audio"),
        (lambda n: n.update(text=0.2), "text features"),
        (lambda n: n["layers"].__setitem__(20, 0.3), "each layer alone"),
        (lambda n: n["layers"].__setitem__(3, float("nan")), "each layer alone"),
        (lambda n: n["speed"].update(step_s=10.2), "step time"),
        (lambda n: n["speed"].update(peak_gib=200.0), "peak memory"),
        (lambda n: n["clips"]["cat"].update(finite=False), "clip cat"),
        (lambda n: n["clips"]["cat"].update(brightness=2.0), "clip cat"),
        (lambda n: n["clips"]["cat"].update(brightness=float("nan")), "clip cat"),
        (lambda n: n["clips"]["cat"].update(frozen=0.9), "clip cat"),
        (lambda n: n["clips"]["cat"].update(silent=1.0), "clip cat"),
        (lambda n: n["clips"]["text"].update(jump=40.0), "clip text"),
    ):
        assert failed(change) == [row], row


def test_lossy_ignores_numbers_only():
    def change(n):
        n["numbers"]["5"].update(video=0.5)
        n["clips"]["cat"].update(loudness=0.0)

    assert failed(change, lossy=True) == ["clip cat"]


def test_speed_is_not_compared_across_machines():
    def change(n):
        n["node"] = "n2"
        n["speed"].update(step_s=20.0)

    assert failed(change) == []
