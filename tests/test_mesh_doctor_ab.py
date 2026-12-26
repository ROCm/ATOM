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
# a run whose scrapes do not cover its window, or one without engine scrapes.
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
if (run.parent / f"bare-{{config}}-{{index}}").exists():
    change["engine"] = False
make_run(run.parent, run.name, **change)
"""

# The numbers a configuration is judged on, and whether more of one is better.
MORE_IS_BETTER = {
    "cache.L3": True,
    "cache.L5": True,
    "cache.L5_gpu": True,
    "cache.efficiency": True,
    "info.estimate_exact": True,
    "cache.miss_per_request.L5": False,
    "load.ttft_s": False,
    "client.ttft_p50_s": False,
    "client.ttft_p90_s": False,
    "client.output_tokens_per_s": True,
    "load.queue_share": False,
    "load.idle_while_waiting": False,
    "load.empty_while_waiting": False,
    "load.misplaced_wait": False,
    "load.misplaced_wait_bound": False,
    "load.imbalance_p90": False,
    "load.queue_slowest_over_fastest": False,
    "client.itl_p90_ms": False,
    "decision.regret_p90_ms": False,
    "overhead.dispatch_wait_ms": False,
    "path.outside_engines_s": False,
}
# What the one-sided reading says of a judged number.
ONE_SIDED_KEYS = (
    "worse",
    "cost",
    "spread",
    "runs",
    "excludes_above",
    "cost_share",
    "excludes_above_share",
)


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

    def by_hand(
        self, numbers: dict, noise: str = "A", configs=("A", "B"), more=None
    ) -> dict:
        """The report of a plan whose scorecards are written by hand, with no
        run made. `numbers` gives, per number of a card, the values of the
        noise pair (`pair`) and of each configuration's rounds; the cards of
        a configuration it does not name lack the number. `more` is put on
        every card as it is."""
        commands = {name: {"command": "true"} for name in configs}
        path = self.root / "by_hand.json"
        path.write_text(
            json.dumps({"configs": commands, "noise": noise, "out": "plan_runs"})
        )
        plan = ab.read_plan(path)
        steps = ab.schedule(plan)
        for step in steps:
            card = {
                "run": {"scene": "s", "policy": "p", "backend": "atom", "model": "m"},
                "validity": {"ok": True, "reasons": []},
                "verdict": "by hand",
            } | (more or {})
            for number, values in numbers.items():
                each = values.get("pair" if step["kind"] == "noise" else step["config"])
                if each is None:
                    continue
                node = card
                *parents, leaf = number.split(".")
                for key in parents:
                    node = node.setdefault(key, {})
                node[leaf] = {
                    "value": each[step["round"] - 1],
                    "n": 1,
                    "source": "by hand",
                }
            (plan["out"] / step["run"]).mkdir(exist_ok=True)
            (plan["out"] / step["run"] / "scorecard.json").write_text(json.dumps(card))
            step |= {"status": "done", "ok": True}
        return ab.report(plan, steps)

    def test_no_round_is_judged_by_the_numbers_of_units_that_step_together(self):
        from doctor import compare

        plain = {"metrics": {"load.misplaced_wait": {}}}
        self.assertIs(ab.judged(plain), ab.BETTER)
        stepped = {"metrics": {"load.misplaced_wait": {}, compare.IN_STEP: {}}}
        judged = ab.judged(stepped)
        for path in compare.STEPPED:
            self.assertIn(path, ab.BETTER)
            self.assertNotIn(path, judged)
        self.assertEqual(len(judged), len(ab.BETTER) - len(compare.STEPPED))
        self.assertIn("load.queue_share", judged)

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
            # The report gives the noise pair as the configuration `noise`.
            (
                {"configs": {n: {"command": "x"} for n in ("plain", "noise")}},
                "a configuration cannot be named noise",
            ),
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

    def test_a_plan_of_no_known_form_is_named(self):
        both = {name: {"command": "x"} for name in "AB"}
        for wrong, why in (
            ([], "not a plan: a JSON object whose `configs` is"),
            ({"configs": ["A", "B"]}, "not a plan: a JSON object whose `configs` is"),
            (
                {"configs": both | {"B": {"command": 5}}},
                "configuration B has no command",
            ),
            ({"configs": both | {"B": "x"}}, "configuration B has no command"),
            ({"configs": both, "rounds": "3"}, "`rounds` is a whole number"),
            ({"configs": both, "rounds": True}, "`rounds` is a whole number"),
            (
                {"configs": both, "order": "ABABAB"},
                "`order` is a list of configuration",
            ),
            # Each configuration three times, beside a name that is none.
            (
                {"configs": both, "order": list("ABC") * 3},
                "every configuration equally",
            ),
            (
                {"configs": both, "order": [["x"], "A", "B"] * 3},
                "every configuration equally",
            ),
            (
                {"configs": both, "noise": ["A"]},
                "`noise` is the name of a configuration",
            ),
            ({"configs": both, "out": 5}, "`out` is a path"),
            ({"configs": both, "jobs": "2"}, "`jobs` is a whole number"),
        ):
            path = self.root / "wrong.json"
            path.write_text(json.dumps(wrong))
            with self.subTest(wrong), self.assertRaisesRegex(rundir.RunError, why):
                ab.read_plan(path)
            # The command says so in one line and ends with 2, not in a traceback.
            said = io.StringIO()
            with contextlib.redirect_stderr(said):
                self.assertEqual(cli.main(["ab", str(path), "--dry-run"]), 2)
            self.assertRegex(said.getvalue(), rf"^doctor ab: {path}: [^\n]+\n$")
        # A key that is null is a key that is not given.
        unset = dict.fromkeys(("rounds", "order", "noise", "out", "jobs"))
        path.write_text(json.dumps({"configs": both} | unset))
        plan = ab.read_plan(path)
        self.assertEqual(
            {key: plan.get(key) for key in unset},
            {
                "rounds": 3,
                "order": None,
                "noise": "A",
                "out": self.root.resolve() / "wrong_runs",
                "jobs": None,
            },
        )
        self.assertEqual(len(ab.schedule(plan)), 8)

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
        # One-sided: B is shown worse in no number. The engines' numbers do
        # not differ between any two runs, so no cost above 0 is left open.
        self.assertEqual(list(result["one_sided"]), ["B"])
        reading = result["one_sided"]["B"]
        self.assertEqual(reading["worse"], [])
        self.assertEqual(
            reading["numbers"]["cache.L5"],
            {
                "worse": False,
                "cost": 0.0,
                "spread": 0.0,
                "runs": 5,
                "excludes_above": 0.0,
                "cost_share": 0.0,
                "excludes_above_share": 0.0,
            },
        )
        text = printed.getvalue()
        self.assertRegex(
            text, r"\nONE-SIDED  B against A, \d+ numbers judged: none shown worse\. "
        )
        self.assertIn(
            "  cache.L5                     B: not shown worse beyond 0.00 pt "
            "(0.0% of A's mean)\n",
            text,
        )
        self.assertNotIn("not worse in any number", text)
        self.assertIn(
            "  cache.L3                     B: better, won 3 of 3 rounds", text
        )
        self.assertIn("controllable share  A: 60.0%, 60.0%, 60.0%", text)
        self.assertIn(
            "ROUTING COMPARISON  baseline A (3)  against B (3), noise (2)", text
        )
        # Bucket by bucket B's rounds are set against A's. The pair is two
        # more runs of A, not a configuration: A's five runs make ten pairs.
        pairs = found["paired"]
        self.assertEqual(list(pairs["ttft_s"]), ["B"])
        self.assertEqual(
            [each["runs"] for each in pairs["ttft_s"]["B"]["rounds"]],
            [["04-B-r1", "03-A-r1"], ["05-B-r2", "06-A-r2"], ["08-B-r3", "07-A-r3"]],
        )
        self.assertEqual(
            {name: len(each) for name, each in pairs["ttft_s_same"].items()},
            {"A": 10, "B": 3},
        )
        self.assertIn(
            ["02-noise-A-2", "01-noise-A-1"],
            [each["runs"] for each in pairs["ttft_s_same"]["A"]],
        )
        # Every request of every run has its first token after 0.5 s.
        self.assertIn(
            "  runs of A against each other, 10 pairs: the larger side holds 0% to 0% "
            "of the buckets, the median difference is up to 0.000 s\n",
            text,
        )

    def test_the_noise_is_the_spread_of_all_runs_of_the_noise_configuration(self):
        def metric(pair, rounds, other):
            def cell(values, **more):
                known = [v for v in values if v is not None]
                return {"values": values, "spread": max(known) - min(known)} | more

            cells = {
                "A": cell(rounds),
                "B": cell(other, diff=-0.3),
                "noise": cell(pair),
            }
            widest = max(cells, key=lambda name: cells[name]["spread"])
            cells["B"]["ratio"] = -0.3 / cells[widest]["spread"]
            return {
                "configs": cells,
                "noise": cells[widest]["spread"],
                "noise_from": widest,
            }

        # The pair differs by 0.2 and A's rounds by 0.3, but the five runs of A by 0.8.
        wide = metric([4.9, 4.7], [4.1, 4.2, 4.4], [4.0, 4.1, 4.2])
        # Here the rounds of B spread wider than all runs of A: nothing changes.
        kept = metric([4.5, 4.4], [4.4, 4.5, 4.6], [3.0, 4.0, 5.0])
        # A run that left a number out is not counted.
        holes = metric([4.5, None], [4.4, None, 4.6], [4.4, 4.5, 4.6])
        before = json.loads(json.dumps([kept, holes]))
        found = {"metrics": {"wide": wide, "kept": kept, "holes": holes}}
        ab.widen_noise(found, "A")
        self.assertAlmostEqual(wide["noise"], 0.8)
        self.assertEqual(wide["noise_from"], "all runs of A")
        self.assertAlmostEqual(wide["configs"]["B"]["ratio"], -0.3 / 0.8)
        self.assertEqual([kept, holes], before)
        self.assertEqual(kept["noise_from"], "B")

    def test_the_report_holds_a_difference_against_all_runs_of_the_noise_configuration(
        self,
    ):
        # B is 0.5 s faster in every round. The pair of A differs by 0.2 s and
        # A's rounds by 0.3 s, but A's five runs by 0.8 s: within the noise.
        numbers = {
            "load.ttft_s": {
                "pair": (4.9, 4.7),
                "A": (4.1, 4.2, 4.4),
                "B": (3.6, 3.7, 3.9),
            }
        }
        result = self.by_hand(numbers)
        metric = result["comparison"]["metrics"]["load.ttft_s"]
        self.assertAlmostEqual(metric["noise"], 0.8)
        self.assertEqual(metric["noise_from"], "all runs of A")
        self.assertAlmostEqual(metric["configs"]["B"]["diff"], -0.5)
        self.assertEqual(result["rounds_won"]["load.ttft_s"]["B"], {"won": 3, "of": 3})
        self.assertEqual(
            result["conclusion"], {"load.ttft_s": {"B": "within the noise"}}
        )
        # The noise measured on B: its pair (3.5, 3.3) and its rounds are five
        # runs within 0.6 s. A's rounds are not B's runs.
        numbers["load.ttft_s"]["pair"] = (3.5, 3.3)
        result = self.by_hand(numbers, noise="B")
        metric = result["comparison"]["metrics"]["load.ttft_s"]
        self.assertAlmostEqual(metric["noise"], 0.6)
        self.assertEqual(metric["noise_from"], "all runs of B")
        self.assertEqual(
            result["conclusion"], {"load.ttft_s": {"B": "within the noise"}}
        )

    def test_the_one_sided_reading_says_what_the_rounds_can_exclude(self):
        result = self.by_hand(
            {
                # 0.9 s slower in every round, less than A's five runs spread (1.0 s).
                "client.ttft_p90_s": {
                    "pair": (4.2, 4.8),
                    "A": (4.0, 4.6, 5.0),
                    "B": (4.9, 5.5, 5.9),
                },
                # Never faster, 1.9 s slower in the mean: B's own rounds spread
                # 4.0 s, the five runs of A 0.2 s.
                "load.ttft_s": {
                    "pair": (4.05, 4.15),
                    "A": (4.0, 4.1, 4.2),
                    "B": (4.0, 6.0, 8.0),
                },
                # 2.0 and 3.0 s slower in two rounds, 0.05 s faster in one.
                "client.ttft_p50_s": {
                    "pair": (4.05, 4.15),
                    "A": (4.0, 4.1, 4.2),
                    "B": (3.95, 6.1, 7.2),
                },
                # The router's own time: 1.1 ms and 0.1 s more in every round.
                "overhead.dispatch_wait_ms": {
                    "pair": (2.35, 2.45),
                    "A": (2.4, 2.3, 2.5),
                    "B": (3.5, 3.4, 3.6),
                },
                "path.outside_engines_s": {
                    "pair": (0.305, 0.315),
                    "A": (0.30, 0.31, 0.32),
                    "B": (0.40, 0.41, 0.42),
                },
            }
        )
        # Against the widest spread of any configuration, B's own included,
        # the three times to first token are within the noise.
        self.assertEqual(
            result["conclusion"],
            {
                "load.ttft_s": {"B": "within the noise"},
                "client.ttft_p50_s": {"B": "within the noise"},
                "client.ttft_p90_s": {"B": "within the noise"},
                "overhead.dispatch_wait_ms": {"B": "worse"},
                "path.outside_engines_s": {"B": "worse"},
            },
        )
        for path, won in (
            ("load.ttft_s", 0),
            ("client.ttft_p50_s", 1),
            ("client.ttft_p90_s", 0),
            ("overhead.dispatch_wait_ms", 0),
            ("path.outside_engines_s", 0),
        ):
            self.assertEqual(result["rounds_won"][path]["B"], {"won": won, "of": 3})
        reading = result["one_sided"]["B"]
        self.assertEqual(
            reading["worse"],
            ["load.ttft_s", "overhead.dispatch_wait_ms", "path.outside_engines_s"],
        )
        # Per number: worse, the cost, the spread of A's five runs, the cost
        # the rounds exclude (cost + spread), the two as shares of A's mean.
        for path, worse, cost, spread, mean in (
            ("client.ttft_p90_s", False, 0.9, 1.0, 13.6 / 3),
            ("load.ttft_s", True, 1.9, 0.2, 4.1),
            ("client.ttft_p50_s", False, 1.65, 0.2, 4.1),
            ("overhead.dispatch_wait_ms", True, 1.1, 0.2, 2.4),
            ("path.outside_engines_s", True, 0.1, 0.02, 0.31),
        ):
            number = reading["numbers"][path]
            self.assertEqual(sorted(number), sorted(ONE_SIDED_KEYS), path)
            self.assertIs(number["worse"], worse, path)
            self.assertEqual(number["runs"], 5, path)
            for key, value in (
                ("cost", cost),
                ("spread", spread),
                ("excludes_above", cost + spread),
                ("cost_share", cost / mean),
                ("excludes_above_share", (cost + spread) / mean),
            ):
                self.assertAlmostEqual(number[key], value, msg=f"{path} {key}")
        text = ab.render(result)
        self.assertNotIn("not worse in any number", text)
        lines = text.splitlines()
        at = lines.index(
            "ONE-SIDED  B against A, 5 numbers judged: worse in load.ttft_s, "
            "overhead.dispatch_wait_ms, path.outside_engines_s. Worse is a mean worse "
            "by more than the runs of A spread, with no round won; else the number is "
            "not shown worse beyond the cost this A/B can exclude, the difference of "
            "the means plus that spread. The spread of B's own runs is left out of it"
        )
        beyond = "worse by {} of A's mean), beyond the {} that 5 runs of A spread"
        open_to = "not shown worse beyond {} of A's mean)"
        said = (
            ("load.ttft_s", beyond.format("1.900 s (46.3%", "0.200 s")),
            ("client.ttft_p50_s", open_to.format("1.850 s (45.1%")),
            ("client.ttft_p90_s", open_to.format("1.900 s (41.9%")),
            ("overhead.dispatch_wait_ms", beyond.format("1.10 ms (45.8%", "0.20 ms")),
            ("path.outside_engines_s", beyond.format("0.100 s (32.3%", "0.020 s")),
        )
        self.assertEqual(
            lines[at + 1 : at + 6], [f"  {path:<28} B: {each}" for path, each in said]
        )
        # The reading ends there: the comparison's text follows.
        self.assertTrue(lines[at + 6].startswith("ROUTING COMPARISON  baseline A (3)"))

    def test_the_one_sided_reading_goes_by_the_baseline_s_runs_alone(self):
        # The pair is B's here: 3.0 and 9.0 s are no runs of A, whose three
        # rounds spread 1.0 s. B is 0.9 s slower in every round.
        numbers = {
            "client.ttft_p90_s": {
                "pair": (3.0, 9.0),
                "A": (4.0, 4.6, 5.0),
                "B": (4.9, 5.5, 5.9),
            }
        }
        result = self.by_hand(numbers, noise="B")
        number = result["one_sided"]["B"]["numbers"]["client.ttft_p90_s"]
        self.assertEqual(number["runs"], 3)
        self.assertAlmostEqual(number["spread"], 1.0)
        self.assertAlmostEqual(number["excludes_above"], 1.9)
        self.assertFalse(number["worse"])
        # A tenth of a second more in every round, and A's rounds spread 1.0 s
        # less: now the same cost is beyond what A's runs differ by.
        numbers["client.ttft_p90_s"] |= {"A": (4.5, 4.5, 4.6), "B": (5.5, 5.5, 5.6)}
        result = self.by_hand(numbers, noise="B")
        number = result["one_sided"]["B"]["numbers"]["client.ttft_p90_s"]
        self.assertAlmostEqual(number["spread"], 0.1)
        self.assertAlmostEqual(number["cost"], 1.0)
        self.assertTrue(number["worse"])
        # All runs of B, the pair among them, spread 6.0 s: within that noise.
        self.assertEqual(
            result["conclusion"], {"client.ttft_p90_s": {"B": "within the noise"}}
        )
        self.assertIn(
            f"\n  {'client.ttft_p90_s':<28} B: worse by 1.000 s (22.1% of A's mean), "
            "beyond the 0.100 s that 3 runs of A spread\n",
            ab.render(result),
        )

    def test_the_noise_pair_counts_among_the_runs_of_its_configuration(self):
        # Every card has the same three buckets of 10 s, 1.0 s in each.
        over_time = {
            "window": {"seconds": {"value": 30.0, "n": 3, "source": "by hand"}},
            "series": {
                "bucket_s": 10.0,
                "seconds": [5.0, 15.0, 25.0],
                "requests": [1, 1, 1],
                "ttft_s": [1.0, 1.0, 1.0],
            },
        }
        numbers = {
            "load.ttft_s": {"pair": (1.0, 1.0), "A": (1.0,) * 3, "B": (1.0,) * 3}
        }
        for noise, pairs in (("A", {"A": 10, "B": 3}), ("B", {"A": 3, "B": 10})):
            found = self.by_hand(numbers, noise=noise, more=over_time)["comparison"]
            # Bucket by bucket only B is set against the baseline, round by round.
            self.assertEqual(list(found["paired"]["ttft_s"]), ["B"], noise)
            counted = {"bucket_s": 10.0, "of": 3, "buckets": 3, "lower": 0, "higher": 0}
            self.assertEqual(
                found["paired"]["ttft_s"]["B"]["rounds"][0],
                {"runs": ["04-B-r1", "03-A-r1"], "median_diff_s": 0.0} | counted,
            )
            # The pair's two runs are runs of the configuration it was made of.
            among = found["paired"]["ttft_s_same"]
            self.assertEqual({n: len(each) for n, each in among.items()}, pairs)
            self.assertIn(
                [f"02-noise-{noise}-2", f"01-noise-{noise}-1"],
                [pair["runs"] for pair in among[noise]],
            )

    def test_a_configuration_with_an_equals_sign_in_its_name(self):
        # Name and path go to the comparison apart: neither is cut at a `=`.
        slower = {"pair": (4.05, 4.15), "c=1": (4.0, 4.1, 4.2), "c=2": (5.0, 5.1, 5.2)}
        result = self.by_hand(
            {"load.ttft_s": slower}, noise="c=1", configs=("c=1", "c=2")
        )
        found = result["comparison"]
        self.assertEqual(
            {name: len(config["runs"]) for name, config in found["configs"].items()},
            {"c=1": 3, "c=2": 3, "noise": 2},
        )
        self.assertEqual(
            [run["name"] for run in found["configs"]["c=2"]["runs"]],
            ["04-c=2-r1", "05-c=2-r2", "08-c=2-r3"],
        )
        self.assertEqual(result["conclusion"], {"load.ttft_s": {"c=2": "worse"}})

    def test_every_judged_number_has_its_better_side(self):
        self.assertEqual(set(ab.BETTER), set(MORE_IS_BETTER))
        # A's five runs spread 1.0; B lies 3.0 to one side in every round.
        low, high = (7.0, 7.5, 8.0), (13.0, 13.5, 14.0)
        for b_is_worse in (True, False):
            result = self.by_hand(
                {
                    path: {
                        "pair": (10.4, 10.6),
                        "A": (10.0, 10.5, 11.0),
                        "B": low if more == b_is_worse else high,
                    }
                    for path, more in MORE_IS_BETTER.items()
                }
            )
            reading = result["one_sided"]["B"]
            for path in MORE_IS_BETTER:
                self.assertEqual(
                    result["rounds_won"][path]["B"],
                    {"won": 0 if b_is_worse else 3, "of": 3},
                    path,
                )
                self.assertEqual(
                    result["conclusion"][path]["B"],
                    "worse" if b_is_worse else "better",
                    path,
                )
                number = reading["numbers"][path]
                self.assertIs(number["worse"], b_is_worse, path)
                self.assertEqual(number["cost"], 3.0 if b_is_worse else -3.0, path)
                self.assertEqual(number["spread"], 1.0, path)
                # 3.0 + 1.0 is the least cost left open; none where B is 3.0 better.
                self.assertEqual(
                    number["excludes_above"], 4.0 if b_is_worse else 0.0, path
                )
            listed = [path for path in ab.BETTER if b_is_worse]
            self.assertEqual(reading["worse"], listed)
            said = f"worse in {', '.join(listed)}" if listed else "none shown worse"
            self.assertIn(
                f"\nONE-SIDED  B against A, 21 numbers judged: {said}. Worse is ",
                ab.render(result),
            )

    def test_a_number_that_was_not_judged_gives_no_reading(self):
        # The cards have no number with a better side: nothing is concluded.
        even = {"pair": (0.6, 0.6), "A": (0.6, 0.6, 0.6), "B": (0.6, 0.6, 0.6)}
        result = self.by_hand({"controllable_share": even})
        self.assertIsNone(result["conclusion"])
        why = (
            "no number was judged: no configuration has, in every round, a "
            "number with a better side that the baseline has too"
        )
        self.assertEqual(result["why_no_conclusion"], [why])
        self.assertNotIn("one_sided", result)
        text = ab.render(result)
        self.assertIn("NO CONCLUSION\n  no number was judged: ", text)
        self.assertNotIn("ONE-SIDED", text)
        # C's cards lack the number B is judged on: C has no reading.
        slower = {"pair": (4.05, 4.15), "A": (4.0, 4.1, 4.2), "B": (5.0, 5.1, 5.2)}
        result = self.by_hand({"load.ttft_s": slower}, configs="ABC")
        self.assertEqual(len(result["schedule"]), 11)
        self.assertEqual(result["conclusion"], {"load.ttft_s": {"B": "worse"}})
        self.assertEqual(list(result["one_sided"]), ["B"])
        text = ab.render(result)
        self.assertIn(
            "\nONE-SIDED  B against A, 1 number judged: worse in load.ttft_s. ", text
        )
        self.assertEqual(text.count("ONE-SIDED"), 1)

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
        # The one-sided reading is a conclusion too: there is none.
        self.assertNotIn("one_sided", result)
        self.assertNotIn("ONE-SIDED", text)

    def test_a_plan_under_a_directory_with_an_equals_sign(self):
        # `c=768` is part of the path of every run, not a configuration's name.
        where = self.root / "c=768"
        where.mkdir()
        plan = where / "plan.json"
        plan.write_text(self.plan().read_text())
        runs = where / "plan_runs"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["ab", str(plan)]), 0)
        result = json.loads((runs / "ab_report.json").read_text())
        self.assertEqual([s["status"] for s in result["schedule"]], ["done"] * 8)
        self.assertEqual(
            {n: len(c["runs"]) for n, c in result["comparison"]["configs"].items()},
            {"A": 3, "B": 3, "noise": 2},
        )
        self.assertEqual(result["conclusion"]["cache.L3"]["B"], "better")
        # Again: every run has its card and is kept.
        made = (runs / "calls.log").read_text().split()
        self.assertEqual(len(made), 8)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["ab", str(plan)]), 0)
        self.assertEqual((runs / "calls.log").read_text().split(), made)
        result = json.loads((runs / "ab_report.json").read_text())
        self.assertEqual([s.get("kept") for s in result["schedule"]], [True] * 8)

    def test_a_round_without_engine_scrapes_is_left_out_of_the_buckets(self):
        # The third round of both configurations has no engine scrapes, so its
        # cards have no series. The report is made all the same.
        (self.out / "bare-A-3").touch()
        (self.out / "bare-B-3").touch()
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            self.assertEqual(cli.main(["ab", str(self.plan())]), 0)
        result = json.loads((self.out / "ab_report.json").read_text())
        found = result["comparison"]
        why = "08-B-r3 has no series; 07-A-r3 has no series"
        rounds = found["paired"]["ttft_s"]["B"]["rounds"]
        self.assertEqual([each.get("left_out") for each in rounds], [None, None, why])
        self.assertEqual(rounds[2], {"runs": ["08-B-r3", "07-A-r3"], "left_out": why})
        note = (
            "note: time to first token by bucket: round 3 of B (08-B-r3 against "
            f"07-A-r3) is left out: {why}"
        )
        self.assertIn(note, found["flags"])
        self.assertNotIn("why_no_conclusion", result)  # a note voids nothing
        text = printed.getvalue()
        self.assertIn(f"\n{note}\n", text)
        self.assertIn(
            f"\n  B round 3 (08-B-r3 against 07-A-r3): left out: {why}\n", text
        )
        # Of the ten pairs of A's runs the four with its third round are left out.
        left = [
            each for each in found["paired"]["ttft_s_same"]["A"] if "left_out" in each
        ]
        self.assertEqual(
            sorted(each["runs"] for each in left),
            [
                ["01-noise-A-1", "07-A-r3"],
                ["02-noise-A-2", "07-A-r3"],
                ["07-A-r3", "03-A-r1"],
                ["07-A-r3", "06-A-r2"],
            ],
        )
        self.assertIn(
            "  runs of A against each other, 10 pairs: the larger side holds 0% to 0% "
            "of the buckets, the median difference is up to 0.000 s (4 left out)\n",
            text,
        )


if __name__ == "__main__":
    unittest.main()
