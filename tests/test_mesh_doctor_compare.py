# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`doctor compare`: scorecards side by side, differences against the noise."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / ".github/scripts/atomesh/observability"
sys.path[:0] = [str(SCRIPTS), str(Path(__file__).resolve().parent)]

from doctor import cli, compare, rundir


class CompareTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def card(self, name: str, policy: str = "p", ok: bool = True, **given) -> str:
        """A directory with a scorecard: `cache__L5=0.6` is a number of the
        card, `units`, `commit` and `scene` are of its run block."""
        run = {"scene": given.pop("scene", "s"), "policy": policy, "backend": "atom"}
        run |= {"model": "m", "pool": "prefill"}
        run |= {"units": given.pop("units", ["http://a:1@0", "http://a:1@1"])}
        run |= {k: given.pop(k) for k in ("commit", "config") if k in given}
        verdict = "close" if ok else "data insufficient for a verdict: a gap"
        card = {"run": run, "validity": {"ok": ok, "reasons": []}, "verdict": verdict}
        for path, value in given.items():
            node = card
            *parents, leaf = path.split("__")
            for key in parents:
                node = node.setdefault(key, {})
            node[leaf] = {"value": value, "n": 1, "source": "test"}
        (self.root / name).mkdir()
        (self.root / name / "scorecard.json").write_text(json.dumps(card))
        return str(self.root / name)

    def cards(self) -> list[str]:
        """A baseline of two rounds, one run of another policy, two rounds of a third."""
        return [
            "base=" + self.card("a1", cache__L5=0.60, load__ttft_s=2.0),
            "base=" + self.card("a2", cache__L5=0.62, load__ttft_s=2.0),
            self.card("b1", policy="pb", cache__L5=0.70, load__ttft_s=3.0),
            self.card("c1", config="c", cache__L5=0.61, cache__L3=0.5),
            self.card("c2", config="c", cache__L5=0.66),
        ]

    def test_rounds_their_spread_and_the_differences_against_it(self):
        result = compare.compare(self.cards())
        self.assertEqual(result["baseline"], "base")
        self.assertEqual(list(result["configs"]), ["base", "s_pb", "c"])
        self.assertEqual(
            [run["name"] for run in result["configs"]["base"]["runs"]], ["a1", "a2"]
        )
        self.assertTrue(result["comparable"], result["flags"])
        reuse = result["metrics"]["cache.L5"]
        # The widest spread of a configuration with rounds: c's 0.05, not the baseline's 0.02.
        self.assertAlmostEqual(reuse["noise"], 0.05)
        self.assertEqual(reuse["noise_from"], "c")
        base, other, third = (reuse["configs"][n] for n in ("base", "s_pb", "c"))
        self.assertEqual(base["values"], [0.60, 0.62])
        self.assertAlmostEqual(base["mean"], 0.61)
        self.assertAlmostEqual(base["spread"], 0.02)
        self.assertNotIn("diff", base)
        self.assertNotIn("spread", other)
        self.assertAlmostEqual(other["diff"], 0.09)
        self.assertAlmostEqual(other["ratio"], 1.8)
        self.assertNotIn("round_diffs", other)
        self.assertAlmostEqual(third["diff"], 0.025)
        self.assertAlmostEqual(third["ratio"], 0.5)
        for got, want in zip(third["round_diffs"], (0.01, 0.04)):
            self.assertAlmostEqual(got, want)
        # Rounds that agree give no noise to divide by; a number one round lacks stays null.
        wait = result["metrics"]["load.ttft_s"]
        self.assertEqual(wait["noise"], 0.0)
        self.assertAlmostEqual(wait["configs"]["s_pb"]["diff"], 1.0)
        self.assertNotIn("ratio", wait["configs"]["s_pb"])
        self.assertNotIn("c", wait["configs"])
        routed = result["metrics"]["cache.L3"]
        self.assertEqual(routed["configs"]["c"]["values"], [0.5, None])
        self.assertNotIn("noise", routed)
        self.assertNotIn("diff", routed["configs"]["c"])

    def test_runs_that_must_not_be_compared_are_flagged(self):
        same = [
            self.card("a1", cache__L5=0.6),
            self.card("b1", policy="pb", cache__L5=0.7),
        ]
        self.assertEqual(compare.compare(same)["flags"], [])
        moved = self.card("b2", policy="pb", units=["http://b:1@0"], cache__L5=0.7)
        result = compare.compare([same[0], moved])
        self.assertEqual(
            result["flags"],
            ["not comparable: the runs differ in hosts: a (a1); b (b2)"],
        )
        self.assertFalse(result["comparable"])
        self.assertEqual(
            result["configs"]["s_pb"]["run"],
            {"backend": "atom", "model": "m", "hosts": "b"},
        )
        built = self.card("b3", policy="pb", commit="abc", cache__L5=0.7)
        other = self.card("a3", commit="def", cache__L5=0.6)
        self.assertEqual(
            compare.compare([other, built])["flags"],
            ["not comparable: the runs differ in commit: def (a3); abc (b3)"],
        )
        broken = self.card("b4", policy="pb", ok=False, scene="t", cache__L5=0.7)
        result = compare.compare([same[0], broken])
        self.assertEqual(
            result["flags"],
            [
                "not comparable: b4 has no verdict: data insufficient for a verdict: a gap",
                "note: scenes differ: s, t",
            ],
        )
        self.assertFalse(result["comparable"])
        self.assertFalse(result["configs"]["t_pb"]["runs"][0]["ok"])

    def test_every_number_of_the_live_routing_is_compared(self):
        # Not a card's validity or series, nor its shadow section: a shadow
        # policy decides nothing. A number that only has the name is compared.
        one = {"value": 0.5, "n": 1, "source": "x"}
        card = {
            "run": {"scene": "s"},
            "window": {
                "warmup_s": 10.0,
                "seconds": {"value": 5, "n": 1, "source": "x"},
            },
            "cache": {
                "L2": one | {"reference": "r", "references": {"r": one}},
                "shadow": one,
            },
            "shadow": {"policy": "p", "agreement": {"agreed": one}},
            "series": {"load": {"value": 1, "n": 1, "source": "x"}},
            "validity": {"ok": True, "reasons": []},
            "verdict": "v",
        }
        self.assertEqual(
            dict(compare.numbers(card)),
            {
                "window.seconds": 5.0,
                "cache.L2": 0.5,
                "cache.L2.references.r": 0.5,
                "cache.shadow": 0.5,
            },
        )

    def test_a_shadow_section_is_no_difference_of_the_live_routing(self):
        def shadowed(name: str, agreed: float, saved: float, **given) -> str:
            where = self.card(name, cache__L5=0.6, load__ttft_s=2.0, **given)
            path = Path(where) / "scorecard.json"
            card = json.loads(path.read_text())
            shares = {"agreed": agreed, "other_target": 1 - agreed, "no_pick": 0.0}
            card["shadow"] = {
                "policy": "agentic",
                "live_policy": "p",
                "agreement": {
                    name: {"value": share, "n": 1, "source": "t"}
                    for name, share in shares.items()
                },
                "one_step": {
                    "said": "one step",
                    "tokens_saved_per_request": {"value": saved, "n": 1, "source": "t"},
                },
            }
            path.write_text(json.dumps(card))
            return where

        plain = self.card("plain", cache__L5=0.6, load__ttft_s=2.0)
        cards = [
            plain,
            "with=" + shadowed("s1", 0.9, -22.3),
            "with=" + shadowed("s2", 0.5, 40.0),
        ]
        result = compare.compare(cards)
        # Runs that differ in their shadow sections alone do not differ.
        self.assertEqual(sorted(result["metrics"]), ["cache.L5", "load.ttft_s"])
        for metric in result["metrics"].values():
            self.assertEqual(metric["noise"], 0.0)
            self.assertEqual(metric["configs"]["with"]["diff"], 0.0)
        self.assertTrue(result["comparable"])
        self.assertEqual(
            result["flags"],
            [
                (
                    "note: shadow policies (s_p: none; with: agentic) decide nothing: what the "
                    "runs' shadow sections differ by is no difference of the live routing, and "
                    "no number of them is compared"
                )
            ],
        )
        self.assertNotIn("shadow", result["configs"]["s_p"]["runs"][0])
        self.assertEqual(
            [run["shadow"] for run in result["configs"]["with"]["runs"]],
            [
                {
                    "policy": "agentic",
                    "agreed": 0.9,
                    "other_target": 1 - 0.9,
                    "no_pick": 0.0,
                    "tokens_saved_per_request": -22.3,
                },
                {
                    "policy": "agentic",
                    "agreed": 0.5,
                    "other_target": 0.5,
                    "no_pick": 0.0,
                    "tokens_saved_per_request": 40.0,
                },
            ],
        )
        lines = compare.render(result).splitlines()
        self.assertEqual(
            lines[3:7],
            [
                "  with  s1: close",
                (
                    "          shadow agentic, not compared: agreed 90.0%, other unit 10.0%, "
                    "no pick 0.0%; one step ahead cost 22 tokens a request"
                ),
                "  with  s2: close",
                (
                    "          shadow agentic, not compared: agreed 50.0%, other unit 50.0%, "
                    "no pick 0.0%; one step ahead saved 40 tokens a request"
                ),
            ],
        )
        self.assertEqual([line for line in lines[7:] if "shadow" in line], [])
        # A card whose section has the agreement alone, and cards without one.
        path = self.root / "s2/scorecard.json"
        card = json.loads(path.read_text())
        del card["shadow"]["one_step"], card["shadow"]["agreement"]["no_pick"]
        path.write_text(json.dumps(card))
        result = compare.compare(cards)
        self.assertEqual(
            result["configs"]["with"]["runs"][1]["shadow"],
            {"policy": "agentic", "agreed": 0.5, "other_target": 0.5},
        )
        self.assertTrue(
            compare.render(result)
            .splitlines()[6]
            .endswith("not compared: agreed 50.0%, other unit 50.0%")
        )
        self.assertEqual(compare.compare([plain, plain])["flags"], [])

    def test_the_command_prints_the_text_and_writes_both_forms(self):
        out, printed = self.root / "out", io.StringIO()
        with contextlib.redirect_stdout(printed):
            self.assertEqual(
                cli.main(["compare", *self.cards(), "--output", str(out)]), 0
            )
        text = printed.getvalue()
        self.assertEqual(text, (out / "comparison.txt").read_text())
        for line in (
            "ROUTING COMPARISON  baseline base (2)  against s_pb (1), c (2)   (runs in brackets)",
            "  base  a1: close",
            "cache.L5   noise 5.00 pt (rounds of c)",
            "  base          61.00%  [60.00%, 62.00%]",
            "  s_pb          70.00%  +9.00 pt  1.8 x noise",
            "  c             63.50%  [61.00%, 66.00%]  +2.50 pt  0.5 x noise",
            "load.ttft_s   noise 0.000 s (rounds of base)",
            "  s_pb         3.000 s  +1.000 s  the rounds do not differ",
            "  c     -",
            "cache.L3",
            "  c             50.00%  [50.00%, -]",
        ):
            self.assertIn(line + "\n", text)
        written = json.loads((out / "comparison.json").read_text())
        self.assertEqual(written, compare.compare(self.cards_again()))
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            self.assertEqual(cli.main(["compare", *self.cards_again(), "--json"]), 0)
        self.assertEqual(json.loads(printed.getvalue()), written)
        for arguments, why in (
            ([str(self.root / "a1")], "compare needs two scorecards or more"),
            (
                [str(self.root / "a1"), str(self.root / "none")],
                "scorecard.json is missing",
            ),
        ):
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors):
                self.assertEqual(cli.main(["compare", *arguments]), 2)
            self.assertIn(why, errors.getvalue())
        with self.assertRaises(rundir.RunError):
            compare.load(str(self.root / "nowhere"))

    def cards_again(self) -> list[str]:
        """The arguments of `cards` for the directories it already wrote."""
        return [
            f"base={self.root / 'a1'}",
            f"base={self.root / 'a2'}",
            *(str(self.root / name) for name in ("b1", "c1", "c2")),
        ]


if __name__ == "__main__":
    unittest.main()
