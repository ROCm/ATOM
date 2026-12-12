# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`doctor gate`: scorecards of a scenario matrix against a baseline file."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / ".github/scripts/atomesh/observability"
sys.path[:0] = [str(SCRIPTS), str(Path(__file__).resolve().parent)]

from doctor import cli, gate

# Reuse to 0.5 point below the baseline or more, the hit branch within 5
# points, and a time that only informs, 20% above at most.
BASELINE = {
    "format": 1,
    "cells": {
        "s": {
            "p": {
                "cache.L5": {
                    "baseline": 0.96,
                    "direction": "higher",
                    "tolerance": {"points": 0.5},
                },
                "decision.branches.hit": {
                    "baseline": 0.8,
                    "direction": "equal",
                    "tolerance": {"points": 5.0},
                    "judges": True,
                },
                "load.ttft_s": {
                    "baseline": 2.0,
                    "direction": "lower",
                    "tolerance": {"share": 0.2},
                    "judges": False,
                },
            }
        }
    },
}


class GateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.count = 0

    def card(
        self, reuse=0.96, hit=0.8, ttft=2.0, ok=True, scene="s", policy="p"
    ) -> str:
        self.count += 1
        card = {
            "run": {"scene": scene, "policy": policy},
            "window": {"seconds": {"value": 600, "n": 1, "source": "t"}},
            "cache": (
                {} if reuse is None else {"L5": {"value": reuse, "n": 1, "source": "t"}}
            ),
            "decision": {"branches": {"hit": {"value": hit, "n": 1, "source": "t"}}},
            "load": {"ttft_s": {"value": ttft, "n": 1, "source": "t"}},
            "validity": {"ok": ok, "reasons": []},
            "verdict": "v",
        }
        where = self.root / f"card{self.count}"
        where.mkdir()
        (where / "scorecard.json").write_text(json.dumps(card))
        return str(where)

    def cell(self, *cards: str) -> dict:
        return gate.judge(list(cards), BASELINE)["cells"][0]

    def test_a_number_is_within_its_tolerance_by_its_direction(self):
        for passes, numbers in (
            (True, {}),
            (True, {"reuse": 0.9551}),  # 0.49 point below
            (False, {"reuse": 0.9549}),
            (True, {"reuse": 0.999}),  # more reuse is never out
            (True, {"hit": 0.849}),
            (False, {"hit": 0.851}),  # a share of placement moved, either way
            (False, {"hit": 0.749}),
            (False, {"reuse": None}),  # a number the card lacks
        ):
            self.assertEqual(self.cell(self.card(**numbers))["pass"], passes, numbers)
        # A time informs: 25% over is said and fails nothing; less time is never out.
        slow = self.cell(self.card(ttft=2.5))
        self.assertTrue(slow["pass"])
        self.assertEqual(slow["attempts"][0]["informs_out"], ["load.ttft_s"])
        self.assertEqual(
            self.cell(self.card(ttft=2.39))["attempts"][0]["informs_out"], []
        )
        self.assertEqual(
            self.cell(self.card(ttft=0.5))["attempts"][0]["informs_out"], []
        )
        metric = self.cell(self.card(reuse=0.95))["attempts"][0]["metrics"]["cache.L5"]
        self.assertEqual(
            {
                k: metric[k]
                for k in ("value", "baseline", "direction", "unit", "judges", "within")
            },
            {"value": 0.95, "baseline": 0.96, "direction": "higher", "unit": "points"}
            | {"judges": True, "within": False},
        )
        self.assertAlmostEqual(metric["allowed"], 0.005)

    def test_a_cell_fails_only_when_every_attempt_is_out(self):
        bad, good = self.card(reuse=0.90), self.card()
        cell = self.cell(bad, good)
        self.assertTrue(cell["pass"])
        self.assertEqual([a["pass"] for a in cell["attempts"]], [False, True])
        self.assertEqual([a["card"] for a in cell["attempts"]], ["card1", "card2"])
        cell = self.cell(bad, self.card(reuse=0.91, hit=0.5))
        self.assertFalse(cell["pass"])
        self.assertEqual(
            cell["offending"], ["cache.L5"]
        )  # out in both; the branch in one
        self.assertEqual(cell["why"], "every attempt is out of tolerance")
        # An attempt whose card has no verdict is out, whatever its numbers.
        cell = self.cell(self.card(ok=False))
        self.assertFalse(cell["pass"])
        self.assertEqual(
            cell["why"], "every attempt is out of tolerance or has no verdict"
        )
        self.assertTrue(self.cell(self.card(ok=False), good)["pass"])

    def test_the_matrix_passes_when_every_cell_of_the_baseline_does(self):
        two = json.loads(json.dumps(BASELINE))
        two["cells"]["s"]["q"] = two["cells"]["s"]["p"]
        result = gate.judge([self.card(), self.card(policy="q")], two)
        self.assertTrue(result["pass"])
        result = gate.judge([self.card(), self.card(policy="q", reuse=0.5)], two)
        self.assertFalse(result["pass"])
        self.assertEqual([c["pass"] for c in result["cells"]], [True, False])
        # A cell of the baseline without a card fails; a card without a baseline does not.
        result = gate.judge([self.card(), self.card(scene="t")], two)
        self.assertFalse(result["pass"])
        self.assertEqual(result["cells"][1]["why"], "no scorecard of this cell")
        self.assertEqual(result["unjudged"], ["t/p"])
        self.assertTrue(
            gate.judge([self.card(), self.card(scene="t")], BASELINE)["pass"]
        )

    def test_the_baseline_is_written_from_cards_and_keeps_what_was_reviewed(self):
        cards = [self.card(reuse=0.97, hit=0.7, ttft=3.0), self.card(reuse=0.5)]
        new, changes = gate.update(cards, None)
        self.assertEqual(len(changes), 1)
        self.assertRegex(changes[0], r"^s/p: new cell, 3 numbers from \S+$")
        entries = new["cells"]["s"]["p"]
        self.assertEqual(
            sorted(entries), ["cache.L5", "decision.branches.hit", "load.ttft_s"]
        )
        self.assertEqual(
            entries["cache.L5"],  # of the first card: the second is a retry
            {
                "baseline": 0.97,
                "direction": "higher",
                "tolerance": {"points": 0.5},
                "judges": True,
            },
        )
        self.assertEqual(entries["decision.branches.hit"]["direction"], "equal")
        self.assertEqual(
            entries["load.ttft_s"],
            {
                "baseline": 3.0,
                "direction": "lower",
                "tolerance": {"share": 0.2},
                "judges": False,
            },
        )
        kept = gate.update(cards, BASELINE)[0]["cells"]["s"]["p"]
        self.assertEqual(
            kept["decision.branches.hit"],
            {
                "baseline": 0.7,
                "direction": "equal",
                "tolerance": {"points": 5.0},
                "judges": True,
            },
        )
        self.assertEqual(
            kept["cache.L5"],
            {"baseline": 0.97, "direction": "higher", "tolerance": {"points": 0.5}},
        )
        self.assertTrue(gate.judge(cards[:1], new)["pass"])

    def test_an_update_drops_nothing_and_refuses_a_card_without_a_verdict(self):
        old = json.loads(json.dumps(BASELINE))
        old["cells"]["s"]["p"]["cache.L3"] = {
            "baseline": 0.9,
            "direction": "higher",
            "tolerance": {"points": 0.5},
        }
        old["cells"]["s"]["q"] = {"cache.L5": dict(old["cells"]["s"]["p"]["cache.L5"])}
        cards = [self.card(reuse=0.97), self.card(scene="t")]
        new, changes = gate.update(cards, old)
        # The cell without a card and the entry the card has no number for stay.
        self.assertEqual(new["cells"]["s"]["q"], old["cells"]["s"]["q"])
        self.assertEqual(new["cells"]["s"]["p"]["cache.L3"]["baseline"], 0.9)
        self.assertEqual(new["cells"]["s"]["p"]["cache.L5"]["baseline"], 0.97)
        self.assertEqual(sorted(new["cells"]), ["s", "t"])
        self.assertEqual(len(changes), 3)
        self.assertRegex(
            changes[0],
            r"^s/p: 4 numbers from \S+; changed cache.L5; "
            r"KEPT AS THEY WERE, the card has no such number: cache.L3$",
        )
        self.assertRegex(changes[1], r"^t/p: new cell, 3 numbers from ")
        self.assertEqual(changes[2], "s/q: KEPT AS IT WAS, no card of this cell")
        # A first card without a verdict gives no reference, whatever its retry says.
        path = self.root / "baseline.json"
        path.write_text(json.dumps(old))
        bad = [self.card(ok=False), self.card(), self.card(scene="t")]
        with self.assertRaisesRegex(
            gate.RunError, r"card without a verdict: \S+ \(s/p\); run"
        ):
            gate.update(bad, old)
        with contextlib.redirect_stderr(io.StringIO()):
            code = cli.main(
                ["gate", *bad, "--baseline", str(path), "--update-baseline"]
            )
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(path.read_text()), old)  # untouched
        with contextlib.redirect_stdout(io.StringIO()) as said:
            code = cli.main(
                ["gate", *cards, "--baseline", str(path), "--update-baseline"]
            )
        self.assertEqual(code, 0)
        self.assertIn("s/q: KEPT AS IT WAS, no card of this cell\n", said.getvalue())
        self.assertEqual(json.loads(path.read_text()), new)

    def test_a_baseline_or_a_card_of_no_known_form_is_named(self):
        card = self.card()
        for change, why in (
            ({"baseline": None}, "entry cache.L5 of s/p has no number `baseline`"),
            ({"direction": "up"}, "entry cache.L5 of s/p has no `direction`"),
            ({"tolerance": {"points": "1"}}, "entry cache.L5 of s/p has a `tolerance`"),
        ):
            wrong = json.loads(json.dumps(BASELINE))
            wrong["cells"]["s"]["p"]["cache.L5"].update(change)
            with self.subTest(why), self.assertRaisesRegex(gate.RunError, why):
                gate.judge([card], wrong)
        path = self.root / "baseline.json"
        path.write_text(json.dumps({"format": 1, "cells": {"s": ["p"]}}))
        with self.assertRaisesRegex(gate.RunError, "not a baseline file"):
            gate.read_baseline(path)
        broken = self.root / "broken"
        broken.mkdir()
        (broken / "scorecard.json").write_text('{"run": {"scene": "s"')
        path.write_text(json.dumps(BASELINE))
        with contextlib.redirect_stderr(io.StringIO()) as said:
            code = cli.main(["gate", str(broken), "--baseline", str(path)])
        self.assertEqual(code, 2)  # not 1: the gate could not judge
        self.assertIn("doctor gate: ", said.getvalue())
        self.assertIn("broken/scorecard.json: ", said.getvalue())

    def test_a_shadow_section_is_not_among_the_numbers_judged(self):
        def shadowed(where: str) -> str:
            path = Path(where) / "scorecard.json"
            card = json.loads(path.read_text())
            agreed = {"value": 0.5, "n": 1, "source": "t"}
            card["shadow"] = {"policy": "agentic", "agreement": {"agreed": agreed}}
            path.write_text(json.dumps(card))
            return where

        plain, beside = self.card(), shadowed(self.card())
        judged = [gate.judge([card], BASELINE)["cells"][0] for card in (plain, beside)]
        for cell in judged:
            cell["attempts"][0].pop("card")
        self.assertEqual(judged[0], judged[1])
        self.assertTrue(judged[1]["pass"])
        # Nothing of it is written into a baseline, and an entry for it is refused.
        apart = "shadow.agreement.agreed"
        entry = {"baseline": 0.5, "direction": "equal", "tolerance": {"points": 5.0}}
        old = json.loads(json.dumps(BASELINE))
        old["cells"]["s"]["p"][apart] = entry
        new, changes = gate.update([beside], old)
        new = new["cells"]["s"]["p"]
        self.assertEqual(sorted(new), sorted(BASELINE["cells"]["s"]["p"]))
        self.assertIn(
            f"; TAKEN OUT, a shadow policy decides nothing: {apart}", changes[0]
        )
        self.assertEqual(
            sorted(gate.update([beside], None)[0]["cells"]["s"]["p"]), sorted(new)
        )
        with self.assertRaises(gate.RunError) as refused:
            gate.judge([beside], old)
        self.assertEqual(
            str(refused.exception),
            "the baseline judges shadow.agreement.agreed of s/p: a shadow policy decides "
            "nothing, and no number of a card's shadow section is judged; take the entry out",
        )
        base = self.root / "baseline.json"
        base.write_text(json.dumps(old))
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            self.assertEqual(cli.main(["gate", beside, "--baseline", str(base)]), 2)
        self.assertIn("doctor gate: the baseline judges shadow.agre", errors.getvalue())
        # A number that only has the word in its name is the live policy's.
        old["cells"]["s"]["p"]["cache.shadow"] = old["cells"]["s"]["p"].pop(apart)
        self.assertFalse(gate.judge([beside], old)["pass"])
        path = Path(beside) / "scorecard.json"
        card = json.loads(path.read_text())
        card["cache"]["shadow"] = {"value": 0.52, "n": 1, "source": "t"}
        path.write_text(json.dumps(card))
        self.assertTrue(gate.judge([beside], old)["pass"])

    def test_the_command_prints_markdown_and_exits_by_the_judgment(self):
        base = self.root / "baseline.json"
        base.write_text(json.dumps(BASELINE))
        out, printed = self.root / "out", io.StringIO()
        cards = [
            self.card(reuse=0.9, ttft=2.5),
            self.card(ok=False),
            self.card(scene="t"),
        ]
        with contextlib.redirect_stdout(printed):
            code = cli.main(
                ["gate", *cards, "--baseline", str(base), "--output", str(out)]
            )
        self.assertEqual(code, 1)
        text = printed.getvalue()
        self.assertEqual(text, (out / "gate.md").read_text())
        row = "| s | p | 2 | attempt 1: `cache.L5` 90.00% (baseline 96.00%, at least 95.50%)"
        row += "<br>attempt 2 (card2): no verdict |"
        self.assertEqual(
            text.splitlines(),
            [
                "## Routing gate: FAIL (1 of 1 cells)",
                "",
                "| Scenario | Policy | Attempts | Out of tolerance |",
                "| --- | --- | --- | --- |",
                row,
                "",
                "Scorecards without a baseline: t/p.",
            ],
        )
        self.assertFalse(json.loads((out / "gate.json").read_text())["pass"])
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            code = cli.main(
                ["gate", self.card(ttft=2.5, hit=0.84), "--baseline", str(base)]
            )
        self.assertEqual(code, 0)
        self.assertEqual(
            printed.getvalue().splitlines(),
            [
                "## Routing gate: pass",
                "",
                "Passed (1): s/p.",
                "",
                "Out of tolerance on numbers that only inform: s/p `load.ttft_s` 2.5 (at most 2.4).",
            ],
        )
        fresh = self.root / "new.json"
        with contextlib.redirect_stdout(io.StringIO()):
            code = cli.main(
                ["gate", cards[0], "--baseline", str(fresh), "--update-baseline"]
            )
        self.assertEqual(code, 0)
        self.assertEqual(
            json.loads(fresh.read_text())["cells"]["s"]["p"]["cache.L5"]["baseline"],
            0.9,
        )
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            code = cli.main(
                ["gate", cards[0], "--baseline", str(self.root / "none.json")]
            )
        self.assertEqual(code, 2)
        self.assertIn("none.json", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
