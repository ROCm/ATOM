# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`doctor ab`: the A/B protocol run on commands that write tiny runs."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

TESTS = Path(__file__).resolve().parent
SCRIPTS = TESTS.parent / ".github/scripts/atomesh/observability"
sys.path[:0] = [str(SCRIPTS), str(TESTS)]

from doctor import ab, cli, rundir

# What a configuration's command does here: a tiny run at the path it is given.
# A has 6 or 7 KV blocks a unit by the round, B has no bound; a marker file
# beside the runs makes one fail, or leaves a run that cannot be analyzed, or
# a run whose scrapes do not cover its window.
MAKER = """
import sys
sys.path.insert(0, {tests!r})
from pathlib import Path
from mesh_doctor_run import make_run
run, config, index = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
with (run.parent / "calls.log").open("a") as log:
    log.write(run.name + chr(10))
if (run.parent / f"fail-{{config}}-{{index}}").exists():
    sys.exit(3)
change = {{"kv_capacity_blocks": "unbounded" if config == "B" else ("6", "7")[index % 2]}}
if (run.parent / f"broken-{{config}}-{{index}}").exists():
    change["bench_end_utc"] = None
if (run.parent / f"gap-{{config}}-{{index}}").exists():
    change["warmup_s"] = "95"
make_run(run.parent, run.name, **change)
"""


class AbTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        maker = self.root / "maker.py"
        maker.write_text(MAKER.format(tests=str(TESTS)))
        self.command = f"{sys.executable} {maker} {{run}} {{config}} {{round}}"
        self.out = self.root / "plan_runs"
        self.out.mkdir()

    def plan(self, **more) -> Path:
        configs = {name: {"command": self.command} for name in ("A", "B")}
        path = self.root / "plan.json"
        path.write_text(json.dumps({"configs": configs} | more))
        return path

    def calls(self) -> list[str]:
        return (self.out / "calls.log").read_text().split()

    def test_the_schedule_measures_the_noise_then_alternates(self):
        result, text = ab.run(self.plan(), dry=True)
        self.assertIsNone(result)
        runs = [line.split()[0] for line in text.splitlines()]
        self.assertEqual(
            runs,
            ["01-noise-A-1", "02-noise-A-2", "03-A-r1", "04-B-r1", "05-B-r2", "06-A-r2"]
            + ["07-A-r3", "08-B-r3"],
        )
        self.assertIn(f"maker.py {self.out}/04-B-r1 B 1", text)
        self.assertFalse((self.out / "calls.log").exists())  # nothing ran
        order = ["B", "A"] * 3
        steps = ab.schedule(ab.read_plan(self.plan(order=order, noise="B")))
        self.assertEqual(
            [s["run"] for s in steps][:4],
            ["01-noise-B-1", "02-noise-B-2", "03-B-r1", "04-A-r1"],
        )
        for wrong, why in (
            ({"rounds": 2}, "3 rounds of each configuration at least"),
            ({"order": ["A", "B", "A", "B", "A"]}, "every configuration equally often"),
            ({"order": ["A", "B"] * 2}, "3 rounds of each configuration at least"),
            ({"noise": "C"}, "noise names C, not a configuration"),
        ):
            with self.assertRaisesRegex(rundir.RunError, why):
                ab.read_plan(self.plan(**wrong))
        # Braces that are not one of the four fields are the shell's.
        shell = {name: {"command": "OUT=${HOME}/{x} run {run} {name}"} for name in "AB"}
        (self.root / "shell.json").write_text(json.dumps({"configs": shell}))
        steps = ab.schedule(ab.read_plan(self.root / "shell.json"))
        self.assertEqual(
            steps[0]["command"],
            f"OUT=${{HOME}}/{{x}} run {self.root}/shell_runs/01-noise-A-1 shell",
        )
        (self.root / "one.json").write_text(
            json.dumps({"configs": {"A": {"command": "x"}}})
        )
        with self.assertRaisesRegex(rundir.RunError, "two configurations or more"):
            ab.read_plan(self.root / "one.json")

    def test_every_round_is_analyzed_and_compared_against_the_noise(self):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            self.assertEqual(cli.main(["ab", str(self.plan())]), 0)
        self.assertEqual(len(self.calls()), 8)
        result = json.loads((self.out / "ab_report.json").read_text())
        self.assertEqual(printed.getvalue(), (self.out / "ab_report.txt").read_text())
        self.assertEqual([s["status"] for s in result["schedule"]], ["done"] * 8)
        self.assertEqual(result["baseline"], "A")
        cards = {
            name: json.loads(Path(path).read_text())
            for name, path in result["cards"].items()
        }
        self.assertEqual(len(cards), 8)
        for name in cards:
            self.assertTrue((self.out / name / "scorecard.html").is_file(), name)
        # The comparison is of the rounds, with the pair of A as a configuration of its own.
        found = result["comparison"]
        self.assertEqual(
            {n: len(c["runs"]) for n, c in found["configs"].items()},
            {"A": 3, "B": 3, "noise": 2},
        )
        level = found["metrics"]["cache.L1"]
        self.assertEqual(
            level["configs"]["A"]["values"],
            [
                cards[n]["cache"]["L1"]["value"]
                for n in ("03-A-r1", "06-A-r2", "07-A-r3")
            ],
        )
        self.assertGreater(level["noise"], 0)  # 6 against 7 blocks a unit
        shares = {
            n: [round(v, 9) for v in each]
            for n, each in result["controllable_share"].items()
        }
        self.assertEqual(shares, {"A": [0.6] * 3, "B": [0.6] * 3})
        # A round is won where the number is better than the baseline's of the same round.
        routed = [
            cards[b]["cache"]["L3"]["value"] - cards[a]["cache"]["L3"]["value"]
            for a, b in (
                ("03-A-r1", "04-B-r1"),
                ("06-A-r2", "05-B-r2"),
                ("07-A-r3", "08-B-r3"),
            )
        ]
        wins = sum(diff > 0 for diff in routed)
        self.assertEqual(result["rounds_won"]["cache.L3"]["B"], {"won": wins, "of": 3})
        self.assertEqual(wins, 3)
        self.assertEqual(result["conclusion"]["cache.L3"]["B"], "better")
        # The engines' numbers are the same in every run: no round is won, nothing is concluded.
        self.assertEqual(result["rounds_won"]["cache.L5"]["B"], {"won": 0, "of": 3})
        self.assertEqual(result["conclusion"]["cache.L5"]["B"], "within the noise")
        self.assertNotIn("why_no_conclusion", result)
        text = printed.getvalue()
        self.assertIn(
            "  cache.L3                     B: better, won 3 of 3 rounds", text
        )
        self.assertIn("controllable share  A: 60.0%, 60.0%, 60.0%", text)
        self.assertIn(
            "ROUTING COMPARISON  baseline A (3)  against B (3), noise (2)", text
        )

    def test_a_failed_round_gives_no_conclusion_and_a_resumed_plan_runs_what_is_left(
        self,
    ):
        (self.out / "fail-B-2").touch()
        (self.out / "broken-A-3").touch()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["ab", str(self.plan())]), 1)
        result = json.loads((self.out / "ab_report.json").read_text())
        self.assertIsNone(result["conclusion"])
        self.assertEqual(
            result["why_no_conclusion"][:2],
            [
                "05-B-r2: the command exited with 3",
                f"07-A-r3: {self.out}/07-A-r3/config.md: the run block lacks bench_end_utc",
            ],
        )
        self.assertEqual([s["status"] for s in result["schedule"]].count("done"), 6)
        self.assertIn(
            "NO CONCLUSION\n  05-B-r2: the command exited with 3",
            (self.out / "ab_report.txt").read_text(),
        )
        # The plan again, the faults gone: only the two rounds run, the others are kept.
        (self.out / "fail-B-2").unlink()
        (self.out / "broken-A-3").unlink()
        before = len(self.calls())
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["ab", str(self.plan())]), 0)
        self.assertEqual(self.calls()[before:], ["05-B-r2", "07-A-r3"])
        result = json.loads((self.out / "ab_report.json").read_text())
        self.assertEqual(
            [s.get("kept", False) for s in result["schedule"]].count(True), 6
        )
        self.assertEqual(result["conclusion"]["cache.L3"]["B"], "better")
        # The run that could not be analyzed is kept beside its second attempt.
        self.assertTrue((self.out / "07-A-r3.failed-1" / "config.md").is_file())
        self.assertTrue((self.out / "07-A-r3" / "scorecard.json").is_file())

    def test_a_run_without_a_verdict_gives_no_conclusion(self):
        (self.out / "gap-B-1").touch()
        result, text = ab.run(self.plan())
        self.assertEqual([s["status"] for s in result["schedule"]], ["done"] * 8)
        self.assertFalse(result["schedule"][3]["ok"])
        self.assertIsNone(result["conclusion"])
        self.assertEqual(len(result["why_no_conclusion"]), 1)
        self.assertRegex(
            result["why_no_conclusion"][0],
            "^not comparable: 04-B-r1 has no verdict: data insufficient for a verdict: ",
        )
        self.assertIn("NO CONCLUSION", text)
        self.assertIn("rounds_won", result)  # the numbers are given all the same


if __name__ == "__main__":
    unittest.main()
