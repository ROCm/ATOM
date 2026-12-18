# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import sys
from types import ModuleType

import pytest
from atomrl.rewards.math_reward import _verl_compute_score, compute_score


def test_compute_score_accepts_last_boxed_answer_without_answer_prefix() -> None:
    result = compute_score(
        r"The absolute value is \(\frac{25}{8}\), so \(m+n=33\). \boxed{33}",
        "33",
    )

    assert result == {"score": 1.0, "acc": True, "pred": "33"}


@pytest.mark.parametrize(
    "answer_line",
    [
        "Answer: 16",
        "**Answer:** 16",
        "**Answer**: 16",
        "**Answer: 16**",
        "Answer: **16**",
        "**Answer:**\n16",
        r"**Answer**: \boxed{16}.",
        r"Answer: \boxed{16}.",
    ],
)
def test_compute_score_reads_markdown_bold_answers(answer_line) -> None:
    result = compute_score(f"so x = 16.\n{answer_line}", "16")

    assert result == {"score": 1.0, "acc": True, "pred": "16"}
    assert compute_score(answer_line.replace("16", "15"), "16")["score"] == -1.0


@pytest.mark.parametrize("value", ["16 *", "16**", "*16", "**16", r"\boxed{16} *"])
def test_compute_score_keeps_unpaired_asterisks(value) -> None:
    assert compute_score(f"Answer: {value}", "16")["score"] == -1.0


def test_verl_score_raises_without_math_verify(monkeypatch) -> None:
    """It used to score every response 0.0 without a word."""
    from atomrl.rewards import math_verify_reward

    def missing(*_args, **_kwargs):
        raise ImportError("No module named 'math_verify'")

    monkeypatch.setattr(math_verify_reward, "compute_math_verify_reward", missing)
    with pytest.raises(ImportError, match="math_verify"):
        _verl_compute_score("math", "answer", "expected")


def test_math_verify_contains_malformed_expression_failures(monkeypatch) -> None:
    from atomrl.rewards import math_verify_reward

    errors = ModuleType("math_verify.errors")
    errors.TimeoutException = type("TimeoutException", (BaseException,), {})
    monkeypatch.setitem(sys.modules, "math_verify", ModuleType("math_verify"))
    monkeypatch.setitem(sys.modules, "math_verify.errors", errors)

    def verifier(_golds, _preds):
        raise RuntimeError("malformed expression")

    monkeypatch.setattr(math_verify_reward, "_verifier", lambda: verifier)

    assert math_verify_reward.hf_math_verify_score("answer", "expected")["score"] == 0.0
