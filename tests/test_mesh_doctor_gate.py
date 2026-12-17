# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`doctor gate`: scorecards of a scenario matrix against a baseline file,
and the workflow that runs the matrix, retries and judges."""

import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / ".github/scripts/atomesh/observability"
sys.path[:0] = [str(SCRIPTS), str(Path(__file__).resolve().parent)]

from doctor import cli, gate, scorecard
from mesh_doctor_run import make_run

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
        self,
        reuse=0.96,
        hit=0.8,
        ttft=2.0,
        ok=True,
        scene="s",
        policy="p",
        more: dict | None = None,
    ) -> str:
        """A card directory; `more` adds numbers by their key paths."""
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
        for path, value in (more or {}).items():
            node = card
            *parents, leaf = path.split(".")
            for key in parents:
                node = node.setdefault(key, {})
            node[leaf] = {"value": value, "n": 1, "source": "t"}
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
        new, changes, left = gate.update(cards, None)
        self.assertEqual((len(changes), left), (1, []))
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

    def test_an_update_drops_nothing(self):
        old = json.loads(json.dumps(BASELINE))
        old["cells"]["s"]["p"]["cache.L3"] = {
            "baseline": 0.9,
            "direction": "higher",
            "tolerance": {"points": 0.5},
        }
        old["cells"]["s"]["q"] = {"cache.L5": dict(old["cells"]["s"]["p"]["cache.L5"])}
        cards = [self.card(reuse=0.97), self.card(scene="t")]
        new, changes, left = gate.update(cards, old)
        # The cell without a card and the entry the card has no number for stay.
        self.assertEqual(new["cells"]["s"]["q"], old["cells"]["s"]["q"])
        self.assertEqual(new["cells"]["s"]["p"]["cache.L3"]["baseline"], 0.9)
        self.assertEqual(new["cells"]["s"]["p"]["cache.L5"]["baseline"], 0.97)
        self.assertEqual(sorted(new["cells"]), ["s", "t"])
        self.assertEqual((len(changes), left), (3, []))
        self.assertRegex(
            changes[0],
            r"^s/p: 4 numbers from \S+; changed cache.L5; "
            r"KEPT AS THEY WERE, the card has no such number: cache.L3$",
        )
        self.assertRegex(changes[1], r"^t/p: new cell, 3 numbers from ")
        self.assertEqual(changes[2], "s/q: KEPT AS IT WAS, no card of this cell")
        path = self.root / "baseline.json"
        path.write_text(json.dumps(old))
        with contextlib.redirect_stdout(io.StringIO()) as said:
            code = cli.main(
                ["gate", *cards, "--baseline", str(path), "--update-baseline"]
            )
        self.assertEqual(code, 0)
        self.assertIn("s/q: KEPT AS IT WAS, no card of this cell\n", said.getvalue())
        self.assertEqual(json.loads(path.read_text()), new)

    def test_an_update_takes_a_cells_first_card_that_has_a_verdict(self):
        """A card without a verdict is no reference. The retry that has one
        is; a cell without any stays as it was, and the command says so."""
        old = json.loads(json.dumps(BASELINE))
        old["cells"]["s"]["q"] = {"cache.L5": dict(old["cells"]["s"]["p"]["cache.L5"])}
        cards = [
            self.card(ok=False, reuse=0.5),  # card1: s/p, the first measurement
            self.card(reuse=0.97),  # card2: its first retry
            self.card(reuse=0.91),  # card3: its second
            self.card(ok=False, scene="t"),  # card4: a cell the baseline lacks
            self.card(ok=False, policy="q"),  # card5 and card6: s/q
            self.card(ok=False, policy="q", reuse=0.2),
        ]
        new, changes, left = gate.update(cards, old)
        self.assertEqual(new["cells"]["s"]["p"]["cache.L5"]["baseline"], 0.97)
        self.assertEqual(new["cells"]["s"]["q"], old["cells"]["s"]["q"])
        self.assertEqual(sorted(new["cells"]), ["s"])
        self.assertEqual(
            changes,
            [
                (
                    "s/p: 3 numbers from card2; PASSED OVER, a card without a verdict "
                    "is no reference: card1; changed cache.L5"
                ),
                "s/q: KEPT AS IT WAS, no card of this cell has a verdict: card5, card6",
                "t/p: NOT WRITTEN, no card of this cell has a verdict: card4",
            ],
        )
        self.assertEqual(left, ["s/q", "t/p"])
        # The file is written with what could be taken, and the status says it is not all.
        path = self.root / "baseline.json"
        path.write_text(json.dumps(old))
        said, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(said), contextlib.redirect_stderr(errors):
            code = cli.main(
                ["gate", *cards, "--baseline", str(path), "--update-baseline"]
            )
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(path.read_text()), new)
        self.assertEqual(
            said.getvalue().splitlines()[-1],
            f"{path}: 4 numbers; to be reviewed before it is committed",
        )
        self.assertEqual(
            errors.getvalue(),
            f"doctor gate: {path} is written without s/q, t/p: no card of the cell "
            "has a verdict\n",
        )
        # With a retry that has a verdict for every cell nothing is left out.
        with contextlib.redirect_stdout(io.StringIO()):
            code = cli.main(
                ["gate", *cards[:2], "--baseline", str(path), "--update-baseline"]
            )
        self.assertEqual(code, 0)
        # A `validity` of no known form is no verdict either.
        odd = Path(self.card(scene="u")) / "scorecard.json"
        card = json.loads(odd.read_text())
        two = {"format": 1, "cells": {"u": {"p": BASELINE["cells"]["s"]["p"]}}}
        self.assertTrue(gate.judge([str(odd.parent)], two)["pass"])
        for validity in ("ok", {"ok": "true"}, {}):
            card["validity"] = validity
            odd.write_text(json.dumps(card))
            with self.subTest(validity=validity):
                self.assertEqual(gate.update([str(odd.parent)], None)[2], ["u/p"])
                self.assertFalse(gate.judge([str(odd.parent)], two)["pass"])

    def test_an_update_refuses_an_old_file_the_gate_could_not_read(self):
        card = self.card(reuse=0.97)
        whole = BASELINE["cells"]["s"]["p"]["cache.L5"]
        for path, entry, why in (
            ("cache.L5", 0.96, "entry cache.L5 of s/p is not an object"),
            (
                "cache.L5",
                {"baseline": 0.5, "tolerance": {"points": 0.5}},
                "entry cache.L5 of s/p has no `direction` of higher, lower or equal",
            ),
            # Also an entry whose number the card lacks, which the update carries over.
            ("cache.L9", "higher", "entry cache.L9 of s/p is not an object"),
        ):
            old = json.loads(json.dumps(BASELINE))
            old["cells"]["s"]["p"][path] = entry
            with self.subTest(why):
                with self.assertRaisesRegex(gate.RunError, f"the baseline's {why}$"):
                    gate.update([card], old)
                # What `judge` refuses, the update refuses: it writes no file `judge` cannot read.
                with self.assertRaisesRegex(gate.RunError, f"the baseline's {why}$"):
                    gate.judge([card], old)
        # And in a cell that has no card this time.
        old = json.loads(json.dumps(BASELINE))
        old["cells"]["s"]["q"] = {"cache.L5": whole | {"baseline": "0.96"}}
        with self.assertRaisesRegex(
            gate.RunError, "entry cache.L5 of s/q has no number `baseline`"
        ):
            gate.update([card], old)
        # The command ends with 2, one line, and the file as it was, to the byte.
        file = self.root / "baseline.json"
        text = json.dumps(old, separators=(",", ":"))
        file.write_text(text)
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            code = cli.main(
                ["gate", card, "--baseline", str(file), "--update-baseline"]
            )
        self.assertEqual(code, 2)
        self.assertEqual(
            errors.getvalue(),
            "doctor gate: the baseline's entry cache.L5 of s/q has no number `baseline`\n",
        )
        self.assertEqual(file.read_text(), text)
        # A card that cannot be read: no file is made where there was none.
        empty = self.root / "empty"
        empty.mkdir()
        fresh = self.root / "fresh.json"
        with contextlib.redirect_stderr(io.StringIO()):
            code = cli.main(
                [
                    "gate",
                    card,
                    str(empty),
                    "--baseline",
                    str(fresh),
                    "--update-baseline",
                ]
            )
        self.assertEqual(code, 2)
        self.assertFalse(fresh.exists())
        # An entry for a shadow number is taken out whatever its form: it is not carried over.
        old = json.loads(json.dumps(BASELINE))
        old["cells"]["s"]["p"]["shadow.agreement.agreed"] = 0.5
        new, changes, _ = gate.update([card], old)
        self.assertEqual(
            sorted(new["cells"]["s"]["p"]), sorted(BASELINE["cells"]["s"]["p"])
        )
        self.assertIn(
            "; TAKEN OUT, a shadow policy decides nothing: shadow.", changes[0]
        )

    def test_a_baseline_or_a_card_of_no_known_form_is_named(self):
        card = self.card()
        for change, why in (
            ({"baseline": None}, "entry cache.L5 of s/p has no number `baseline`"),
            # true is no number, though Python counts with it.
            ({"baseline": True}, "entry cache.L5 of s/p has no number `baseline`"),
            ({"direction": "up"}, "entry cache.L5 of s/p has no `direction`"),
            ({"tolerance": {"points": "1"}}, "entry cache.L5 of s/p has a `tolerance`"),
            ({"tolerance": {"share": True}}, "entry cache.L5 of s/p has a `tolerance`"),
            ({"tolerance": [0.5]}, "entry cache.L5 of s/p has a `tolerance`"),
        ):
            wrong = json.loads(json.dumps(BASELINE))
            wrong["cells"]["s"]["p"]["cache.L5"].update(change)
            with self.subTest(why), self.assertRaisesRegex(gate.RunError, why):
                gate.judge([card], wrong)
        for entry in (0.96, "higher", [0.96], None, True):
            wrong = json.loads(json.dumps(BASELINE))
            wrong["cells"]["s"]["p"]["cache.L5"] = entry
            with (
                self.subTest(entry=entry),
                self.assertRaisesRegex(
                    gate.RunError, "entry cache.L5 of s/p is not an object"
                ),
            ):
                gate.judge([card], wrong)
        path = self.root / "baseline.json"
        path.write_text(json.dumps({"format": 1, "cells": {"s": ["p"]}}))
        with self.assertRaisesRegex(gate.RunError, "not a baseline file"):
            gate.read_baseline(path)
        # A file without `cells` is not an empty baseline: a key that is
        # misspelled would judge nothing and pass.
        for text in ("{}", json.dumps({"format": 1, "Cells": BASELINE["cells"]})):
            path.write_text(text)
            with self.subTest(text[:20]):
                with self.assertRaisesRegex(gate.RunError, "not a baseline file"):
                    gate.read_baseline(path)
                errors = io.StringIO()
                with contextlib.redirect_stderr(errors):
                    code = cli.main(["gate", card, "--baseline", str(path)])
                self.assertEqual(code, 2)
                self.assertEqual(
                    errors.getvalue(),
                    f"doctor gate: {path}: not a baseline file: `cells` is scene -> "
                    "policy -> entries\n",
                )
        path.write_text(json.dumps({"format": 1, "cells": {}}))
        self.assertEqual(gate.read_baseline(path)["cells"], {})
        # A file of another format is not read as if it were of this one.
        path.write_text(json.dumps(BASELINE | {"format": 2}))
        with self.assertRaisesRegex(
            gate.RunError, "baseline.json: `format` is 2: this tool reads format 1$"
        ):
            gate.read_baseline(path)
        # A card that does not say which cell it is of.
        for run in (None, "s/p", {"scene": "s"}, {"scene": "s", "policy": ""}):
            where = Path(self.card())
            odd = json.loads((where / "scorecard.json").read_text())
            if run is None:
                del odd["run"]
            else:
                odd["run"] = run
            (where / "scorecard.json").write_text(json.dumps(odd))
            for use in (gate.cells_of, lambda cards: gate.update(cards, None)):
                with (
                    self.subTest(run=run),
                    self.assertRaisesRegex(
                        gate.RunError,
                        f"^{where}: not the scorecard of a run: it has no `run` with a "
                        "`scene` and a `policy`$",
                    ),
                ):
                    use([card, str(where)])
        path.write_text(json.dumps(BASELINE))
        with contextlib.redirect_stderr(io.StringIO()) as said:
            code = cli.main(["gate", str(where), "--baseline", str(path)])
        self.assertEqual(code, 2)  # not 0 with a cell `None/None` that has no baseline
        self.assertIn("not the scorecard of a run", said.getvalue())
        broken = self.root / "broken"
        broken.mkdir()
        (broken / "scorecard.json").write_text('{"run": {"scene": "s"')
        path.write_text(json.dumps(BASELINE))
        with contextlib.redirect_stderr(io.StringIO()) as said:
            code = cli.main(["gate", str(broken), "--baseline", str(path)])
        self.assertEqual(code, 2)  # not 1: the gate could not judge
        self.assertIn("doctor gate: ", said.getvalue())
        self.assertIn("broken/scorecard.json: ", said.getvalue())

    def test_a_baseline_that_is_not_a_finite_number_is_refused(self):
        """NaN and Infinity are JSON to the reader. Against such a baseline
        every number is out of tolerance, or none is: the entry judges
        nothing, and is refused as one of no known form, not judged as a
        cell that failed."""
        card = self.card()
        for given in (float("nan"), float("inf"), float("-inf")):
            wrong = json.loads(json.dumps(BASELINE))
            wrong["cells"]["s"]["p"]["cache.L5"]["baseline"] = given
            why = (
                "the baseline's entry cache.L5 of s/p has a `baseline` that is "
                f"{given}, not a number"
            )
            with self.subTest(given=given):
                for use in (gate.judge, gate.update):
                    with self.assertRaisesRegex(gate.RunError, f"^{why}$"):
                        use([card], wrong)
                # The command ends with 2 and one line, and writes nothing.
                path = self.root / "baseline.json"
                text = json.dumps(wrong)
                path.write_text(text)
                for more in ([], ["--update-baseline"]):
                    errors = io.StringIO()
                    with contextlib.redirect_stderr(errors):
                        code = cli.main(["gate", card, "--baseline", str(path), *more])
                    self.assertEqual(
                        (code, errors.getvalue()), (2, f"doctor gate: {why}\n")
                    )
                    self.assertEqual(path.read_text(), text)

    def test_what_the_update_writes_for_a_number_without_an_entry(self):
        """`DEFAULTS`, number by number: which judge, which only inform, and
        that a number without a default gets no entry."""
        judging = {
            "cache.L0": ("equal", {"points": 0.5}),
            "cache.L1": ("equal", {"points": 0.5}),
            "cache.L2": ("equal", {"points": 0.5}),
            "cache.L3": ("higher", {"points": 0.5}),
            "cache.L5": ("higher", {"points": 0.5}),
            "cache.L5_gpu": ("higher", {"points": 2.0}),
            "cache.efficiency": ("higher", {"points": 5.0}),
            "info.estimate_exact": ("higher", {"points": 2.0}),
            "decision.branches.hit": ("equal", {"points": 5.0}),
            "decision.branches.relocate": ("equal", {"points": 5.0}),
        }
        informing = {
            "controllable_share": ("equal", {"points": 10.0}),
            "load.ttft_s": ("lower", {"share": 0.2}),
            "client.ttft_p50_s": ("lower", {"share": 0.2}),
            "client.ttft_p90_s": ("lower", {"share": 0.2}),
            "client.output_tokens_per_s": ("higher", {"share": 0.2}),
            "load.queue_share": ("lower", {"points": 10.0}),
            "load.idle_while_waiting": ("lower", {"points": 10.0}),
            "load.misplaced_wait": ("lower", {"points": 10.0}),
            "load.misplaced_wait_bound": ("lower", {"points": 10.0}),
            "load.imbalance_p90": ("lower", {"share": 0.2}),
        }
        without = (
            "window.seconds",
            "cache.L4",
            "cache.headroom",
            "client.ttft_s",
            "client.itl_p90_ms",
            "load.queued",
            "capacity.backlogged_share",
            "decision.regret_p90_ms",
        )
        values = {path: 0.5 for path in (*judging, *informing, *without)}
        values |= {"client.ttft_p90_s": 2.0, "client.output_tokens_per_s": 400.0}
        values |= {"load.misplaced_wait": 0.05, "load.misplaced_wait_bound": 0.2}
        card = self.card(reuse=None, more=values)
        new, _, _ = gate.update([card], None)
        expected = {
            path: {
                "baseline": values[path],
                "direction": direction,
                "tolerance": tolerance,
                "judges": path in judging,
            }
            for path, (direction, tolerance) in (judging | informing).items()
        }
        self.assertEqual(new["cells"]["s"]["p"], expected)
        # The numbers that inform fail nothing and are said: a P90 22% above
        # (20% allowed), a rate 24% below, 11 points more misplaced wait (10)
        # at its least and at its most.
        worse = values | {"client.ttft_p90_s": 2.44, "load.misplaced_wait_bound": 0.31}
        worse |= {"client.output_tokens_per_s": 304.0, "load.misplaced_wait": 0.16}
        cell = gate.judge([self.card(reuse=None, more=worse)], new)["cells"][0]
        self.assertTrue(cell["pass"])
        self.assertEqual(
            sorted(cell["attempts"][0]["informs_out"]),
            [
                "client.output_tokens_per_s",
                "client.ttft_p90_s",
                "load.misplaced_wait",
                "load.misplaced_wait_bound",
            ],
        )
        # Within: 18% above, 18% below, 9 points more.
        near = values | {"client.ttft_p90_s": 2.36, "load.misplaced_wait_bound": 0.29}
        near |= {"client.output_tokens_per_s": 328.0, "load.misplaced_wait": 0.14}
        cell = gate.judge([self.card(reuse=None, more=near)], new)["cells"][0]
        self.assertEqual(cell["attempts"][0]["informs_out"], [])

    def test_the_readme_gives_the_defaults_as_they_are(self):
        """The table under `--update-baseline` in the README, row by row."""
        text = (SCRIPTS / "doctor/README.md").read_text()
        table = text.split("| Numbers | Entry |\n| --- | --- |\n")[1].split("\n\n")[0]
        said = {}
        for line in table.splitlines():
            names, entry = (cell.strip() for cell in line.strip("|").split("|"))
            found = re.fullmatch(
                r"(judges?|informs?), `(\w+)` within ([\d.]+)( points?|%)", entry
            )
            self.assertTrue(found, line)
            share = found[4] == "%"
            tolerance = {"share" if share else "points": float(found[3])}
            if share:
                tolerance["share"] /= 100
            prefix = ""
            for name in re.findall(r"`([^`]+)`", names):
                # `.L1` after `cache.L0` is `cache.L1`.
                if name.startswith("."):
                    name = prefix + name
                prefix = name.rsplit(".", 1)[0]
                key = name.replace("<branch>", "")
                said[key] = (found[2], tolerance, found[1].startswith("judge"))
        self.assertEqual(said, {name: tuple(entry) for name, *entry in gate.DEFAULTS})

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
        new, changes, _ = gate.update([beside], old)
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


# Stands in for `atomesh-mocker scenario <file> --out <dir> [--policy <name>]
# --atomesh <bin>`, as the runner goes about a scenario file: its policies in
# the file's order, a run directory `run_<scene>_<policy>` each, and no policy
# after the first whose run fails. A run directory is the tests' tiny run.
# $STANDIN_PLAN says how the runs of a policy go, one word a run, `ok` once
# they are used up:
#   window   one of the five requests of the window failed: the card has no
#            verdict, the runner exits non-zero
#   warmup   the warm-up's request failed: the card is whole, the runner
#            exits non-zero all the same
#   broken   the run is whole and the runner ends with 0; its analysis fails
#   nothing  the runner exits non-zero before the run leaves a directory
RUNNER = """\
import json, os, sys
from pathlib import Path

sys.path.insert(0, os.environ["STANDIN_TESTS"])
from mesh_doctor_run import make_run

file, options = Path(sys.argv[2]), dict(zip(sys.argv[3::2], sys.argv[4::2]))
scenario, out = json.loads(file.read_text()), Path(options["--out"])
plan_file = Path(os.environ["STANDIN_PLAN"])
for policy in (policy["name"] for policy in scenario["router"]["policies"]):
    if options.get("--policy", policy) != policy:
        continue
    plan = json.loads(plan_file.read_text())
    how = (plan.get(f"{scenario['scene']}/{policy}") or ["ok"]).pop(0)
    plan.setdefault("calls", []).append([policy, options.get("--policy"), how])
    plan_file.write_text(json.dumps(plan))
    if how == "nothing":
        sys.exit(f"{file}: a worker did not start")
    run = make_run(out, f"run_{scenario['scene']}_{policy}", scene=scenario["scene"], policy=policy)
    if how == "broken":
        (run / "analysis-fails").write_text("")
    if how in ("window", "warmup"):
        path = run / "bench/requests.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[2 if how == "window" else 0]["status"] = 500
        path.write_text("".join(json.dumps(row) + "\\n" for row in rows))
        sys.exit(f"{run}: 1 of {len(rows)} requests failed")
"""
# `doctor`, but for a run the runner above marked: its analysis ends as one
# that fails while it writes, with the card's directory made and nothing in it.
ANALYZER = """\
import os, runpy, sys

if sys.argv[1] == "analyze" and os.path.exists(os.path.join(sys.argv[2], "analysis-fails")):
    os.makedirs(sys.argv[sys.argv.index("--output") + 1])
    sys.exit("the analysis failed while it wrote")
runpy.run_path(os.environ["STANDIN_DOCTOR"], run_name="__main__")
"""
POLICIES = ("agentic", "round_robin")
SCENARIO = "atom/mesh/mocker/scenarios/a.json"


class WorkflowTest(unittest.TestCase):
    """The steps of .github/workflows/atomesh-routing-gate.yaml from the
    scenario matrix on, run in order as the job runs them, on one scenario
    file of two policies and a stand-in for the scenario runner."""

    @classmethod
    def setUpClass(cls):
        workflow = yaml.safe_load(
            (ROOT / ".github/workflows/atomesh-routing-gate.yaml").read_text()
        )
        steps = workflow["jobs"]["routing_gate"]["steps"]
        matrix = next(i for i, step in enumerate(steps) if step.get("id") == "matrix")
        cls.steps = [step for step in steps[matrix:] if "run" in step]
        cls.result = workflow["env"]["RESULT_DIR"]
        # The baseline of the two cells: what the tiny run gives under each policy.
        with tempfile.TemporaryDirectory() as tmp:
            cards = []
            for policy in POLICIES:
                run = make_run(Path(tmp), f"run_a_{policy}", scene="a", policy=policy)
                scorecard.write(scorecard.analyze(run), run.name, run)
                cards.append(str(run))
            cls.baseline = gate.update(cards, None)[0]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.jobs = 0

    def job(
        self,
        plan: dict,
        baseline: dict | None = None,
        update: bool = False,
        scenes: dict | None = None,
    ):
        """Runs the job in a directory of its own, `self.root`. Returns the
        exit status of each step that ran, by its name, and the job's
        directory of results. `scenes` are the scenario files, a scene and
        its policies each: by default the one file of the two cells."""
        self.jobs += 1
        root = self.root = Path(self.tmp.name) / f"job{self.jobs}"
        (root / SCENARIO).parent.mkdir(parents=True)
        for scene, names in (scenes or {"a": POLICIES}).items():
            policies = [{"name": policy} for policy in names]
            (root / SCENARIO).with_name(f"{scene}.json").write_text(
                json.dumps({"scene": scene, "router": {"policies": policies}})
            )
        (root / "plan.json").write_text(json.dumps(plan))
        (root / "baseline.json").write_text(
            json.dumps(baseline or {"format": 1, "cells": {}})
        )
        (root / "runner.py").write_text(RUNNER)
        (root / "doctor.py").write_text(ANALYZER)
        (root / "bin").mkdir()
        for name, script in (("python3", ""), ("mocker", f' "{root}/runner.py"')):
            (root / "bin" / name).write_text(
                f'#!/bin/sh\nexec "{sys.executable}"{script} "$@"\n'
            )
            (root / "bin" / name).chmod(0o755)
        env = {
            "PATH": f"{root / 'bin'}:{os.environ['PATH']}",
            "PYTHONDONTWRITEBYTECODE": "1",
            "DOCTOR": str(root / "doctor.py"),
            "BASELINE": str(root / "baseline.json"),
            "RESULT_DIR": self.result,
            "RETRIES": "2",
            "MOCKER": str(root / "bin/mocker"),
            "ATOMESH": "atomesh",
            "STANDIN_PLAN": str(root / "plan.json"),
            "STANDIN_TESTS": str(Path(__file__).resolve().parent),
            "STANDIN_DOCTOR": str(SCRIPTS / "doctor"),
            "GITHUB_STEP_SUMMARY": str(root / "summary.md"),
        }
        (root / "summary.md").write_text("")
        outputs: dict = {}

        def holds(condition: str) -> bool:
            # The three forms the workflow uses: step outputs, the input, || and &&.
            text = condition.strip().removeprefix("${{").removesuffix("}}")
            text = re.sub(
                r"steps\.(\w+)\.outputs\.(\w+)",
                lambda found: repr(outputs.get(found[1], {}).get(found[2], "")),
                text,
            )
            text = text.replace("inputs.update_baseline", str(update))
            text = text.replace("||", " or ").replace("&&", " and ")
            return bool(eval(text, {"__builtins__": {}}))

        ran, ok = {}, True
        for step in self.steps:
            # A step runs while every step before it succeeded and its `if`
            # holds; one with always() runs whatever came before.
            condition = step.get("if", "")
            if "always()" not in condition and (
                not ok or (condition and not holds(condition))
            ):
                continue
            written = root / "output.txt"
            written.write_text("")
            done = subprocess.run(
                ["bash", "-c", step["run"]],
                cwd=root,
                env=env | {"GITHUB_OUTPUT": str(written)},
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            ran[step["name"]] = done.returncode
            ok = ok and done.returncode == 0
            if "id" in step:
                lines = written.read_text().splitlines()
                outputs[step["id"]] = dict(line.split("=", 1) for line in lines)
        return ran, root / self.result

    def calls(self) -> list:
        """(policy the runner ran, the --policy it was given) of each run."""
        plan = json.loads((self.root / "plan.json").read_text())
        return [tuple(call[:2]) for call in plan.get("calls", ())]

    def test_a_cell_whose_first_pass_left_no_run_is_run_again_by_its_file(self):
        """A failed request in the file's first policy: the runner runs no
        policy after it. Both cells are run again, the second by the scenario
        file that has it; and the baseline for review takes the retries."""
        ran, result = self.job({"a/agentic": ["window"]}, self.baseline, update=True)
        self.assertEqual(
            (result / "scenario_of.tsv").read_text(),
            f"run_a_agentic\t{SCENARIO}\nrun_a_round_robin\t{SCENARIO}\n",
        )
        self.assertEqual(
            self.calls(),
            [
                ("agentic", None),  # the first pass ends here
                ("agentic", "agentic"),
                ("round_robin", "round_robin"),
            ],
        )
        self.assertEqual(
            sorted(path.name for path in (result / "cards").iterdir()),
            ["run_a_agentic", "run_a_agentic.retry1", "run_a_round_robin.retry1"],
        )
        self.assertEqual(
            ran,
            {
                "Run the scenario matrix": 0,
                "Analyze the runs": 0,
                "Judge the first measurement": 0,
                "Run the failed cells again": 0,
                "Judge every attempt": 0,
                "Write a baseline file for review": 0,
            },
        )
        judged = json.loads((result / "gate.json").read_text())
        self.assertTrue(judged["pass"])
        self.assertEqual(
            [[a["card"] for a in cell["attempts"]] for cell in judged["cells"]],
            [["run_a_agentic", "run_a_agentic.retry1"], ["run_a_round_robin.retry1"]],
        )
        self.assertEqual((result / "died.txt").read_text(), "")
        summary = (self.root / "summary.md").read_text()
        self.assertIn("## Routing gate: pass\n", summary)
        self.assertIn(
            "from run_a_agentic.retry1; PASSED OVER, a card without a verdict is no "
            "reference: run_a_agentic\n",
            summary,
        )
        self.assertEqual(
            json.loads((result / "routing_gate_baseline.json").read_text()),
            self.baseline,
        )

    def test_a_file_that_left_no_run_is_held_by_its_first_run(self):
        """The runner of a file exits before its first policy leaves a
        directory: that run is the one on the list, both cells of the file
        are run again by it, and the list is empty at the end. A second
        file gives the first pass the scorecard the job cannot do without."""
        scenes = {"a": POLICIES, "b": POLICIES[:1]}
        ran, result = self.job({"a/agentic": ["nothing"]}, self.baseline, scenes=scenes)
        self.assertEqual(
            self.calls(),
            [
                ("agentic", None),  # of a: nothing is left
                ("agentic", None),  # of b
                ("agentic", "agentic"),
                ("round_robin", "round_robin"),
            ],
        )
        self.assertEqual(
            sorted(path.name for path in (result / "cards").iterdir()),
            ["run_a_agentic.retry1", "run_a_round_robin.retry1", "run_b_agentic"],
        )
        judged = json.loads((result / "gate.json").read_text())
        self.assertEqual((judged["pass"], judged["unjudged"]), (True, ["b/agentic"]))
        self.assertEqual((result / "died.txt").read_text(), "")
        self.assertEqual(set(ran.values()), {0})
        self.assertNotIn("Fail when the gate failed", ran)

    def test_a_run_whose_analysis_fails_fails_its_cell_and_is_run_again(self):
        """The analysis of one run fails in every attempt and leaves an empty
        card directory each time: the cell is run again as often as a cell
        may be, then fails, and the judgment is written."""
        ran, result = self.job({"a/round_robin": ["broken"] * 3}, self.baseline)
        self.assertEqual(
            self.calls(),
            [
                ("agentic", None),
                ("round_robin", None),
                ("round_robin", "round_robin"),
                ("round_robin", "round_robin"),
            ],
        )
        self.assertEqual(
            sorted(path.name for path in (result / "cards").iterdir()),
            ["run_a_agentic"],
        )
        self.assertEqual(
            ran,
            {
                "Run the scenario matrix": 0,
                "Analyze the runs": 0,
                "Judge the first measurement": 0,
                "Run the failed cells again": 0,
                "Judge every attempt": 0,
                "Fail when the gate failed": 1,
            },
        )
        self.assertEqual(
            (result / "gate.md").read_text().splitlines()[:5],
            [
                "## Routing gate: FAIL (1 of 2 cells)",
                "",
                "| Scenario | Policy | Attempts | Out of tolerance |",
                "| --- | --- | --- | --- |",
                "| a | round_robin | 0 | no scorecard of this cell |",
            ],
        )
        self.assertIn(
            "## Routing gate: FAIL (1 of 2 cells)",
            (self.root / "summary.md").read_text(),
        )

    def test_a_run_that_ended_its_runner_and_passes_is_not_run_again(self):
        """What the workflow's header says of a runner that exits non-zero on
        a run whose card passes all the same: the run stays on the list and
        the job fails, without a retry; with a baseline that has no cell it
        is a warning."""
        plan = {"a/round_robin": ["warmup"]}
        ran, result = self.job(plan, self.baseline)
        self.assertEqual(self.calls(), [("agentic", None), ("round_robin", None)])
        self.assertTrue(json.loads((result / "gate.json").read_text())["pass"])
        self.assertEqual((result / "died.txt").read_text(), "run_a_round_robin\n")
        self.assertNotIn("Run the failed cells again", ran)
        self.assertEqual(ran["Fail when the gate failed"], 1)
        self.assertIn(
            "The scenario runner exited non-zero on a run that was not run again to "
            "its end: run_a_round_robin",
            (self.root / "summary.md").read_text(),
        )
        said = " ".join((SCRIPTS / "doctor/README.md").read_text().split())
        self.assertIn(
            "Only cells that fail the judgment are run again: when the run that ended "
            "the runner has a card that passes all the same (a failed request among "
            "thousands keeps a card's verdict), it is not run again and the job fails.",
            said,
        )
        # While the baseline has no cell the same is a warning: nothing fails.
        ran, result = self.job(plan)
        self.assertEqual((result / "died.txt").read_text(), "run_a_round_robin\n")
        self.assertEqual(set(ran.values()), {0})
        self.assertNotIn("Fail when the gate failed", ran)

    def test_a_runners_exit_is_held_against_the_run_that_ended_it(self):
        """The first policy's run ends the runner and its card passes: the
        second policy, which was not run, is run again by its file and
        passes too, and the job still fails, as the run that ended the
        runner was not run again. Another cell's retry does not clear it."""
        ran, result = self.job({"a/agentic": ["warmup"]}, self.baseline)
        self.assertEqual(
            self.calls(), [("agentic", None), ("round_robin", "round_robin")]
        )
        judged = json.loads((result / "gate.json").read_text())
        self.assertTrue(judged["pass"])
        self.assertEqual(
            [[a["card"] for a in cell["attempts"]] for cell in judged["cells"]],
            [["run_a_agentic"], ["run_a_round_robin.retry1"]],
        )
        self.assertEqual((result / "died.txt").read_text(), "run_a_agentic\n")
        self.assertEqual(ran["Judge every attempt"], 0)
        self.assertEqual(ran["Fail when the gate failed"], 1)

    def test_a_first_baseline_is_written_without_the_cell_that_has_no_verdict(self):
        """With a baseline that has no cell nothing is judged, so nothing is
        run again: the file for review has the other cell, and the step ends
        with the status that says a cell is missing."""
        ran, result = self.job({"a/round_robin": ["window"]}, update=True)
        self.assertEqual(self.calls(), [("agentic", None), ("round_robin", None)])
        self.assertEqual(ran["Judge every attempt"], 0)
        self.assertEqual(ran["Write a baseline file for review"], 1)
        self.assertNotIn("Fail when the gate failed", ran)
        written = json.loads((result / "routing_gate_baseline.json").read_text())
        self.assertEqual(
            written["cells"], {"a": {"agentic": self.baseline["cells"]["a"]["agentic"]}}
        )
        self.assertIn(
            "a/round_robin: NOT WRITTEN, no card of this cell has a verdict: "
            "run_a_round_robin\n",
            (self.root / "summary.md").read_text(),
        )


if __name__ == "__main__":
    unittest.main()
