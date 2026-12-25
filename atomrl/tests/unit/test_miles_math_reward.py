# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The ``miles_math`` scorer: Miles' ``--rm-type math``, 1 / 0 on the last ``\\boxed{}``."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

pytest.importorskip("sympy")
pytest.importorskip("pylatexenc")

from atomrl.rewards.math_verify_reward import score_math_responses

MILES = SimpleNamespace(scorer="miles_math")


@pytest.mark.parametrize(
    ("response", "ground_truth", "score"),
    [
        # The last \boxed{} of the whole response counts, the reasoning's included.
        ("<think>try \\boxed{3}</think>So the answer is \\boxed{34}.", "34", 1.0),
        ("first \\boxed{34}, then on reflection \\boxed{35}", "34", 0.0),
        ("<think>it is \\boxed{34}</think>Done.", "34", 1.0),
        # No \boxed{}: an `Answer:` line alone scores nothing.
        ("The last line.\nAnswer: 34", "34", 0.0),
        ("Answer: \\boxed{\\frac{1}{2}}", "\\frac{1}{2}", 1.0),
        ("Answer: \\boxed{0.5}", "\\frac{1}{2}", 1.0),
        ("Answer: \\boxed{33}", "34", 0.0),
        ("Answer: \\boxed{34", "34", 0.0),
    ],
)
def test_scores_the_last_boxed_answer_one_or_zero(response, ground_truth, score):
    rewards, details = score_math_responses([response], [ground_truth], MILES)
    assert rewards.tolist() == [score]
    assert details[0]["acc"] is (score == 1.0)


def test_differs_from_dapo_where_miles_does():
    responses = ["Answer: 34", "Answer: \\boxed{34}", "Answer: 35"]
    truths = ["34", "34", "34"]
    dapo, _ = score_math_responses(responses, truths, SimpleNamespace(scorer="dapo"))
    miles, details = score_math_responses(responses, truths, MILES)
    assert dapo.tolist() == [1.0, 1.0, -1.0]
    assert miles.tolist() == [0.0, 1.0, 0.0]
    assert [d["pred"] for d in details] == ["[INVALID]", "34", "[INVALID]"]


def test_logs_the_dapo_accuracy_beside_it(caplog):
    with caplog.at_level(logging.INFO, logger="atomrl.rewards.math_verify_reward"):
        score_math_responses(["Answer: 34", "\\boxed{34}"], ["34", "34"], MILES)
    assert "miles_math: n=2 acc=0.500000 dapo_acc=1.000000 both=0.500000" in caplog.text
