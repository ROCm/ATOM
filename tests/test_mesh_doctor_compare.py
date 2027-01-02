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

from doctor import cli, compare, rundir, scorecard
from mesh_doctor_run import make_run


def over_time(
    ttft: list,
    requests: list | None = None,
    width: float = 10.0,
    first: float = 0.0,
    window: float | None = None,
) -> dict:
    """What a card says of its time to first token over the window: buckets
    of `width` seconds from `first` seconds after the window's start, each
    with its mean (None: no first token fell into it) and its requests (one
    where none are given). The window ends with the last bucket, or after
    `window` seconds."""
    count = len(ttft)
    seconds = first + width * count if window is None else window
    return {
        "window": {"seconds": {"value": seconds, "n": 1, "source": "test"}},
        "series": {
            "bucket_s": width,
            "seconds": [first + width * (index + 0.5) for index in range(count)],
            "ttft_s": ttft,
            "requests": requests or [0 if value is None else 1 for value in ttft],
        },
    }


class CompareTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def card(self, name: str, policy: str = "p", ok: bool = True, **given) -> str:
        """A directory with a scorecard: `cache__L5=0.6` is a number of the
        card, `units`, `commit` and `scene` are of its run block, `series`
        is what `over_time` made."""
        run = {"scene": given.pop("scene", "s"), "policy": policy, "backend": "atom"}
        run |= {"model": "m", "pool": "prefill"}
        run |= {"units": given.pop("units", ["http://a:1@0", "http://a:1@1"])}
        run |= {k: given.pop(k) for k in ("commit", "config") if k in given}
        verdict = "close" if ok else "data insufficient for a verdict: a gap"
        card = {"run": run, "validity": {"ok": ok, "reasons": []}, "verdict": verdict}
        card |= given.pop("series", {})
        for path, value in given.items():
            node = card
            *parents, leaf = path.split("__")
            for key in parents:
                node = node.setdefault(key, {})
            node[leaf] = {"value": value, "n": 1, "source": "test"}
        (self.root / name).mkdir(parents=True)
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

    def test_units_that_step_together_are_flagged(self):
        """Cards of a pool whose units inside an engine step together: the
        numbers that set one unit beside another do not order the runs."""
        stepped = [
            self.card("a1", load__empty_while_waiting=0.1, load__units_in_step=4),
            self.card(
                "b1", policy="pb", load__empty_while_waiting=0.4, load__units_in_step=4
            ),
        ]
        result = compare.compare(stepped)
        notes = [flag for flag in result["flags"] if compare.IN_STEP in flag]
        self.assertEqual(len(notes), 1)
        for path in compare.STEPPED:
            self.assertIn(path, notes[0])
        # It is a note: the runs compare, and the numbers are still shown.
        self.assertTrue(result["comparable"])
        self.assertIn("load.empty_while_waiting", result["metrics"])
        self.assertEqual(
            compare.STEPPED, tuple(f"load.{key}" for key in scorecard.PLACED)
        )
        plain = compare.compare(
            [
                self.card("c1", load__empty_while_waiting=0.1),
                self.card("d1", policy="pd", load__empty_while_waiting=0.4),
            ]
        )
        self.assertFalse([flag for flag in plain["flags"] if compare.IN_STEP in flag])

    def test_a_card_of_no_known_form_is_named(self):
        good = self.card("a1", cache__L5=0.6)
        for name, card, why in (
            ("empty", {}, "empty: not a scorecard: no `validity` or no `verdict`"),
            (
                "unjudged",
                {"validity": {"ok": False, "reasons": []}},
                "unjudged: not a scorecard: no `validity` or no `verdict`",
            ),
            (
                "unchecked",
                {"verdict": "close"},
                "unchecked: not a scorecard: no `validity` or no `verdict`",
            ),
            ("listed", [], "listed/scorecard.json: not a scorecard"),
        ):
            (self.root / name).mkdir()
            (self.root / name / "scorecard.json").write_text(json.dumps(card))
            other = str(self.root / name)
            with self.subTest(name), self.assertRaises(rundir.RunError) as raised:
                compare.compare([good, other])
            self.assertTrue(str(raised.exception).endswith(why), raised.exception)
            # The command says so in one line and ends with 2, not in a traceback.
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors):
                self.assertEqual(cli.main(["compare", good, other]), 2)
            self.assertRegex(errors.getvalue(), r"^doctor compare: [^\n]+\n$")
            self.assertIn(why, errors.getvalue())

    def test_a_path_with_an_equals_sign_is_a_path(self):
        # The runs lie under `c=768`: nothing of the path is a configuration.
        cards = [
            self.card("c=768/a1", cache__L5=0.6),
            self.card("c=768/b1", policy="pb", cache__L5=0.7),
        ]
        result = compare.compare(cards)
        self.assertEqual(list(result["configs"]), ["s_p", "s_pb"])
        self.assertEqual(result["configs"]["s_p"]["runs"][0]["name"], "a1")
        # A configuration is what stands before the first `=`.
        named = compare.compare([f"base={cards[0]}", f"tried={cards[1]}"])
        self.assertEqual(list(named["configs"]), ["base", "tried"])
        self.assertAlmostEqual(
            named["metrics"]["cache.L5"]["configs"]["tried"]["diff"], 0.1
        )
        self.assertEqual(compare.load(f"base={cards[0]}")[:2], ("base", "a1"))
        self.assertEqual(compare.load(cards[1])[:2], (None, "b1"))
        # Name and path given apart, as `doctor ab` gives them.
        apart = compare.compare([("base", cards[0]), ("tried", Path(cards[1]))])
        self.assertEqual(apart, named)
        with self.assertRaisesRegex(rundir.RunError, "=768/none/scorecard.json is"):
            compare.read(self.root / "c=768/none")

    def test_the_text_has_every_number_of_the_scorecards_text(self):
        # In this order, each in its unit: base, the other run, the difference.
        shown = {
            "pct": (0.5, 0.6, "50.00%", "60.00%", "+10.00 pt"),
            "s": (2.0, 2.5, "2.000 s", "2.500 s", "+0.500 s"),
            "tok": (30000.0, 30500.0, "30,000 tokens", "30,500 tokens", "+500 tokens"),
            "x": (1.5, 1.75, "1.50", "1.75", "+0.25"),
            "ms": (4.0, 4.5, "4.00 ms", "4.50 ms", "+0.50 ms"),
        }
        numbers = (
            ("controllable_share", "pct"),
            ("load.ttft_s", "s"),
            ("client.ttft_p50_s", "s"),
            ("client.ttft_p90_s", "s"),
            ("client.output_tokens_per_s", "tok"),
            ("load.queue_share", "pct"),
            ("cache.L0", "pct"),
            ("cache.L1", "pct"),
            ("cache.L2", "pct"),
            ("cache.L3", "pct"),
            ("cache.L4", "pct"),
            ("cache.L5", "pct"),
            ("cache.L5_gpu", "pct"),
            ("cache.rr", "pct"),
            ("cache.miss_per_request.L5", "tok"),
            ("cache.headroom", "pct"),
            ("cache.efficiency", "x"),
            ("cache.efficiency_observed", "x"),
            ("cache.efficiency_observed_gpu", "x"),
            ("load.idle_while_waiting", "pct"),
            ("load.empty_while_waiting", "pct"),
            ("load.misplaced_wait", "pct"),
            ("load.misplaced_wait_bound", "pct"),
            ("load.imbalance_p90", "x"),
            ("load.queue_slowest_over_fastest", "x"),
            ("capacity.computed_tokens_per_s_per_unit", "tok"),
            ("capacity.utilization", "x"),
            ("path.outside_engines_s", "s"),
            ("path.handover_s", "s"),
            ("decode.batch", "x"),
            ("decode.step_ms", "ms"),
            ("client.itl_p90_ms", "ms"),
            ("info.estimate_exact", "pct"),
            ("decision.session_switch_rate", "pct"),
            ("decision.regret_p50_ms", "ms"),
            ("decision.regret_p90_ms", "ms"),
            ("overhead.dispatch_wait_ms", "ms"),
        )
        cards = [
            self.card(
                name,
                policy=policy,
                **{
                    path.replace(".", "__"): shown[kind][index]
                    for path, kind in numbers
                },
            )
            for index, (name, policy) in enumerate((("a1", "p"), ("b1", "pb")))
        ]
        text = compare.render(compare.compare(cards))
        at = 0
        for path, kind in numbers:
            _, _, base, other, diff = shown[kind]
            lines = f"\n{path}\n  s_p   {base:>14}\n  s_pb  {other:>14}  {diff}\n"
            self.assertIn(lines, text)
            self.assertGreater(text.index(lines), at, path)
            at = text.index(lines)
        heads = [line for line in text.splitlines()[3:] if not line.startswith(" ")]
        self.assertEqual(heads, [path for path, _ in numbers])

    def test_a_pair_of_rounds_that_is_left_out_is_flagged_with_the_reason(self):
        # Round 1 has the series of both runs: +0.5 s in each of three buckets.
        # Round 2 has no engine scrapes in either run, round 3 in one, and the
        # scrapes of round 4 share no bucket: b4's begin where a4's end.
        early = over_time([1.0, 1.0, 1.0], window=60.0)
        late = over_time([1.0, 1.0, 1.0], first=30.0)
        cards = [
            "A=" + self.card("a1", load__ttft_s=1.0, series=over_time([1.0] * 3)),
            "A=" + self.card("a2", load__ttft_s=1.0),
            "A=" + self.card("a3", load__ttft_s=1.0, series=over_time([1.0] * 3)),
            "A=" + self.card("a4", load__ttft_s=1.0, series=early),
            "B=" + self.card("b1", load__ttft_s=1.5, series=over_time([1.5] * 3)),
            "B=" + self.card("b2", load__ttft_s=1.5),
            "B=" + self.card("b3", load__ttft_s=1.5),
            "B=" + self.card("b4", load__ttft_s=1.5, series=late),
        ]
        result = compare.compare(cards)
        counted = {"bucket_s": 10.0, "of": 3, "buckets": 3, "lower": 0, "higher": 3}
        no_bucket = (
            "none of the 6 buckets of 10 s is covered by the scrapes of both runs "
            "with a first token of each in it"
        )
        self.assertEqual(
            result["paired"]["ttft_s"],
            {
                "B": {
                    "rounds": [
                        {"runs": ["b1", "a1"], "median_diff_s": 0.5} | counted,
                        {
                            "runs": ["b2", "a2"],
                            "left_out": "b2 has no series; a2 has no series",
                        },
                        {"runs": ["b3", "a3"], "left_out": "b3 has no series"},
                        {"runs": ["b4", "a4"], "left_out": no_bucket},
                    ]
                }
            },
        )
        note = (
            "note: time to first token by bucket: round {0} of B (b{0} against a{0}) "
        )
        notes = [
            note.format(2) + "is left out: b2 has no series; a2 has no series",
            note.format(3) + "is left out: b3 has no series",
            note.format(4) + f"is left out: {no_bucket}",
        ]
        self.assertEqual(result["flags"], notes)
        # A note is no reason against the comparison of the numbers.
        self.assertTrue(result["comparable"])
        text = compare.render(result)
        self.assertEqual(text.splitlines()[1:4], notes)
        counts = (
            "below in 0 of 3 buckets of 10 s, above in 3 (the larger side 100%); "
            "median difference +0.500 s"
        )
        for line in (
            f"  B round 1 (b1 against a1): {counts}",
            "  B round 2 (b2 against a2): left out: b2 has no series; a2 has no series",
            "  B round 3 (b3 against a3): left out: b3 has no series",
            f"  B round 4 (b4 against a4): left out: {no_bucket}",
        ):
            self.assertIn(line + "\n", text)
        # The command gets through a last round without a series as well.
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            self.assertEqual(cli.main(["compare", *cards[:2], *cards[4:6]]), 0)
        self.assertIn("  B round 2 (b2 against a2): left out", printed.getvalue())
        # Cards that have no series at all are not said to lack one.
        bare = compare.compare([cards[1], cards[5]])
        self.assertEqual(bare["flags"], [])
        self.assertEqual(bare["paired"], {"ttft_s": {}, "ttft_s_same": {}})
        self.assertNotIn("bucket", compare.render(bare))


class BucketsTest(unittest.TestCase):
    """The time to first token of two runs, bucket by bucket of the window."""

    def test_what_a_card_says_of_its_window(self):
        # Six buckets of 20 s from 2 s on; the last one has no length: its
        # middle is where the fifth one ends.
        card = {
            "window": {"seconds": {"value": 100.0, "n": 5, "source": "test"}},
            "series": {
                "bucket_s": 20.0,
                "seconds": [12.0, 32.0, 52.0, 72.0, 92.0, 102.0],
                "requests": [2, 2, 1, 0, 0, 0],
                "ttft_s": [0.5, 0.5, 0.5, None, None, None],
            },
        }
        self.assertEqual(
            compare.buckets_of(card),
            (
                100.0,
                20.0,
                [
                    (2.0, 22.0, 2, 0.5),
                    (22.0, 42.0, 2, 0.5),
                    (42.0, 62.0, 1, 0.5),
                    (62.0, 82.0, 0, 0.0),
                    (82.0, 102.0, 0, 0.0),
                ],
            ),
        )
        # A last bucket that ends with the last scrape: 10 s from 32 s on.
        card["series"] |= {
            "bucket_s": 16.0,
            "seconds": [8.0, 24.0, 37.0],
            "requests": [3, 4, 1],
            "ttft_s": [1.0, 2.0, 3.0],
        }
        self.assertEqual(
            compare.buckets_of(card)[2],
            [(0.0, 16.0, 3, 1.0), (16.0, 32.0, 4, 2.0), (32.0, 42.0, 1, 3.0)],
        )
        lacks = (
            "lacks the window's seconds or, in its series, bucket_s, seconds, "
            "requests or ttft_s"
        )
        self.assertEqual(
            compare.buckets_of({"window": card["window"]}), "has no series"
        )
        self.assertEqual(compare.buckets_of({"series": card["series"]}), lacks)
        for key in ("bucket_s", "seconds", "requests", "ttft_s"):
            cut = {k: v for k, v in card["series"].items() if k != key}
            self.assertEqual(compare.buckets_of(card | {"series": cut}), lacks, key)
        uneven = card["series"] | {"requests": [3, 4]}
        self.assertEqual(compare.buckets_of(card | {"series": uneven}), lacks)
        # A single bucket has no bucket before it to start from.
        alone = over_time([2.0], [7])
        self.assertEqual(compare.buckets_of(alone), (10.0, 10.0, [(0.0, 10.0, 7, 2.0)]))
        # A card that gives the last bucket's own length is read by it: 6 s
        # about 35 s, 4 s about 5 s, and no bucket of no length.
        card["series"] |= {"seconds": [8.0, 24.0, 35.0], "last_bucket_s": 6.0}
        self.assertEqual(
            compare.buckets_of(card)[2],
            [(0.0, 16.0, 3, 1.0), (16.0, 32.0, 4, 2.0), (32.0, 38.0, 1, 3.0)],
        )
        alone["series"]["last_bucket_s"] = 4.0
        self.assertEqual(compare.buckets_of(alone)[2], [(3.0, 7.0, 7, 2.0)])
        alone["series"]["last_bucket_s"] = 0.0
        self.assertEqual(compare.buckets_of(alone)[2], [])

    def test_the_text_gives_the_runs_of_a_configuration_from_end_to_end(self):
        # Three pairs of the runs of `base`: 3 of 4 buckets on one side, 2 of 4
        # (one bucket even), and one that could not be read.
        counted = {"bucket_s": 10.0, "of": 4, "buckets": 4}
        pairs = [
            {"runs": ["b", "a"], "lower": 3, "higher": 1, "median_diff_s": -0.2},
            {"runs": ["c", "a"], "lower": 1, "higher": 2, "median_diff_s": 0.4},
        ]
        among = [pair | counted for pair in pairs]
        among.append({"runs": ["c", "b"], "left_out": "c has no series"})
        line = (
            "  runs of base against each other, 3 pairs: the larger side holds 50% "
            "to 75% of the buckets, the median difference is up to 0.400 s (1 left out)"
        )
        text = compare.buckets_text({"ttft_s": {}, "ttft_s_same": {"base": among}})
        self.assertEqual(text[1:], [line])
        line = (
            "  runs of base against each other, 1 pair: none set side by side: c has "
            "no series"
        )
        text = compare.buckets_text({"ttft_s": {}, "ttft_s_same": {"base": among[2:]}})
        self.assertEqual(text[1:], [line])

    def test_a_card_s_buckets_cut_again_on_a_grid(self):
        # (start, end, requests, mean). A bucket gives a bucket of the grid the
        # share of its requests that their common time is of its own:
        #   10-20 s: 1 of 2 requests at 1.0 s and 2 of 4 at 2.0 s, mean 5 / 3
        #   20-30 s: 2 of 4 at 2.0 s and 1 of 2 at 4.0 s, mean 8 / 3
        # 0-10 s and 30-40 s are not covered whole.
        buckets = [(5.0, 15.0, 2, 1.0), (15.0, 25.0, 4, 2.0), (25.0, 35.0, 2, 4.0)]
        found = compare.on_grid(buckets, 10.0, 4)
        self.assertEqual([found[0], found[3]], [None, None])
        self.assertAlmostEqual(found[1], 5 / 3)
        self.assertAlmostEqual(found[2], 8 / 3)
        # Less than one request is no mean: half a request in each 5 s.
        lone = [(0.0, 10.0, 1, 3.0), (10.0, 20.0, 0, 0.0)]
        self.assertEqual(compare.on_grid(lone, 5.0, 4), [None] * 4)
        self.assertEqual(compare.on_grid(lone, 10.0, 2), [3.0, None])
        # A missed scrape leaves 2 s uncovered: no bucket of the grid there.
        gap = [(0.0, 10.0, 5, 1.0), (12.0, 22.0, 5, 1.0)]
        self.assertEqual(compare.on_grid(gap, 10.0, 2), [1.0, None])
        # A tenth of a second is the rounding of the card's `seconds`.
        near = [(0.0, 10.0, 5, 1.0), (10.1, 20.1, 5, 1.0)]
        self.assertEqual(compare.on_grid(near, 10.0, 2), [1.0, 1.0])

    def test_the_rounds_are_counted_one_by_one(self):
        # Round 1: both cards have six buckets of 10 s; the four that hold a
        # first token of both differ by -0.5, +0.5, -1.0 and 0.0 s. Round 2:
        # three of 20 s, -0.25, -0.25 and +0.5 s.
        configs = {
            "base": [
                ("b1", over_time([1.0, 2.0, None, 4.0, 1.0, 1.0])),
                ("b2", over_time([1.0, 1.0, 1.0], width=20.0)),
            ],
            "tried": [
                ("t1", over_time([0.5, 2.5, 3.0, 3.0, 1.0, None])),
                ("t2", over_time([0.75, 0.75, 1.5], width=20.0)),
            ],
            "bare": [("n1", {})],
        }
        found = compare.paired(configs, "base")
        self.assertEqual(
            found["ttft_s"]["tried"],
            {
                "rounds": [
                    {
                        "runs": ["t1", "b1"],
                        "bucket_s": 10.0,
                        "of": 6,
                        "buckets": 4,
                        "lower": 2,
                        "higher": 1,
                        "median_diff_s": -0.25,
                    },
                    {
                        "runs": ["t2", "b2"],
                        "bucket_s": 20.0,
                        "of": 3,
                        "buckets": 3,
                        "lower": 2,
                        "higher": 1,
                        "median_diff_s": -0.25,
                    },
                ]
            },
        )
        # One run has no round of the baseline's two to be set against.
        unpaired = (
            "the rounds do not pair up: 1 of the configuration, 2 of the baseline"
        )
        self.assertEqual(
            found["ttft_s"]["bare"],
            {"rounds": [{"runs": ["n1"], "left_out": unpaired}]},
        )
        # The runs of one configuration against each other, in 20 s buckets:
        # b1 has 1.5, 4.0 and 1.0 s there, t1 1.5, 3.0 and 1.0 s.
        twenty = {"bucket_s": 20.0, "of": 3, "buckets": 3}
        self.assertEqual(
            found["ttft_s_same"],
            {
                "base": [
                    {"runs": ["b2", "b1"], "lower": 2, "higher": 0}
                    | twenty
                    | {"median_diff_s": -0.5}
                ],
                "tried": [
                    {"runs": ["t2", "t1"], "lower": 2, "higher": 1}
                    | twenty
                    | {"median_diff_s": -0.75}
                ],
            },
        )
        head = (
            "time to first token by bucket of the window, a run against the "
            "baseline's run of its round. The buckets of a run share its level, "
            "and two runs of one configuration differ this way too: "
        )
        first = (
            "  tried round 1 (t1 against b1): below in 2 of 4 buckets of 10 s, "
            "above in 1 (the larger side 50%); median difference -0.250 s"
        )
        second = (
            "  tried round 2 (t2 against b2): below in 2 of 3 buckets of 20 s, "
            "above in 1 (the larger side 67%); median difference -0.250 s"
        )
        among = (
            "  runs of {} against each other, 1 pair: the larger side holds 67% of "
            "the buckets, the median difference is {} s"
        )
        self.assertEqual(
            compare.buckets_text(found),
            [
                head + "hold a count against the lines `runs of`",
                first,
                second,
                f"  bare round 1 (n1): left out: {unpaired}",
                among.format("base", "0.500"),
                among.format("tried", "0.750"),
            ],
        )
        # Without two runs of a configuration there is nothing to hold it against.
        single = {name: rounds[:1] for name, rounds in configs.items()}
        alone = compare.paired(single, "base")
        self.assertEqual(alone["ttft_s_same"], {})
        self.assertEqual(
            compare.buckets_text(alone)[0],
            head + "no configuration has two runs here to hold a count against",
        )
        self.assertEqual(
            alone["ttft_s"]["bare"],
            {"rounds": [{"runs": ["n1", "b1"], "left_out": "n1 has no series"}]},
        )

    def test_runs_of_one_configuration_are_named_as_such(self):
        # The pair of an A/B is two more runs of `base`: it is not set against
        # the baseline as a configuration, and counts among the runs of `base`.
        def runs(*levels):
            return [(f"r{level}", over_time([float(level)] * 3)) for level in levels]

        configs = {"base": runs(1, 2), "tried": runs(5), "pair": runs(3, 4)}
        found = compare.paired(configs, "base", same={"pair": "base"})
        self.assertEqual(list(found["ttft_s"]), ["tried"])
        self.assertEqual(list(found["ttft_s_same"]), ["base"])
        self.assertEqual(
            [pair["runs"] for pair in found["ttft_s_same"]["base"]],
            [
                ["r2", "r1"],
                ["r3", "r1"],
                ["r4", "r1"],
                ["r3", "r2"],
                ["r4", "r2"],
                ["r4", "r3"],
            ],
        )
        # Every later run is above the earlier one in each of the three buckets.
        medians = [pair["median_diff_s"] for pair in found["ttft_s_same"]["base"]]
        self.assertEqual(medians, [1.0, 2.0, 3.0, 1.0, 2.0, 1.0])
        self.assertEqual(
            compare.buckets_text(found)[2],
            "  runs of base against each other, 6 pairs: the larger side holds 100% "
            "to 100% of the buckets, the median difference is up to 3.000 s",
        )
        apart = compare.paired(configs, "base")
        self.assertEqual(list(apart["ttft_s"]), ["tried", "pair"])
        self.assertEqual(list(apart["ttft_s_same"]), ["base", "pair"])

    def test_runs_of_other_scrape_counts_get_the_same_buckets(self):
        # One card cut its ten minutes into five buckets of 120 s, the other
        # into ten of 60 s: both are read in five of 120 s. The second card's
        # requests weigh its buckets: 3 at 0.5 s and 1 at 2.0 s are 0.875 s.
        #   0.875 - 1.0, 3.0 - 2.0, 3.0 - 3.0, 5.0 - 4.0, 4.0 - 5.0
        wide = over_time([1.0, 2.0, 3.0, 4.0, 5.0], [10] * 5, width=120.0)
        fine = over_time(
            [0.5, 2.0, 2.0, 4.0, 3.0, 3.0, 5.0, 5.0, 4.0, 4.0],
            [3, 1, 1, 1, 2, 2, 1, 3, 1, 1],
            width=60.0,
        )
        counted = {"bucket_s": 120.0, "of": 5, "buckets": 5, "median_diff_s": 0.0}
        self.assertEqual(
            compare.side_by_side(("fine", fine), ("wide", wide)),
            {"runs": ["fine", "wide"], "lower": 2, "higher": 2} | counted,
        )
        self.assertEqual(
            compare.side_by_side(("wide", wide), ("fine", fine)),
            {"runs": ["wide", "fine"], "lower": 2, "higher": 2} | counted,
        )
        # Widths a millisecond apart (scrapes every 2.025 s and every 2.026 s,
        # four a bucket) are no reason against the pair: 405 s in 30 buckets.
        one = over_time([1.0] * 50, width=8.1)
        other = over_time([2.0] * 50, width=8.104)
        self.assertEqual(
            compare.side_by_side(("other", other), ("one", one)),
            {
                "runs": ["other", "one"],
                "bucket_s": 13.5,
                "of": 30,
                "buckets": 30,
                "lower": 0,
                "higher": 30,
                "median_diff_s": 1.0,
            },
        )
        # A window shorter than a bucket has none.
        short = over_time([1.0], window=5.0)
        self.assertEqual(
            compare.side_by_side(("short", short), ("one", one)),
            {
                "runs": ["short", "one"],
                "left_out": "the windows share 5 s, less than a bucket of 10 s",
            },
        )

    def test_a_bucket_is_the_same_seconds_of_both_runs(self):
        # One process seen twice: the time to first token climbs 0.01 s a
        # minute over an hour. The second run's scrapes begin 180 s into its
        # window, so its first bucket is the first run's fourth. Bucket by
        # bucket of the window the two do not differ; by the buckets' numbers
        # the second run would be 0.03 s above in each.
        def climb(minute: int) -> float:
            return round(2.0 + 0.01 * minute, 4)

        whole = over_time([climb(minute) for minute in range(60)], width=60.0)
        late = over_time(
            [climb(minute) for minute in range(3, 60)], width=60.0, first=180.0
        )
        self.assertEqual(late["window"], whole["window"])
        self.assertEqual(
            compare.side_by_side(("late", late), ("whole", whole)),
            {
                "runs": ["late", "whole"],
                "bucket_s": 120.0,
                "of": 30,
                "buckets": 28,
                "lower": 0,
                "higher": 0,
                "median_diff_s": 0.0,
            },
        )
        # Scrapes that begin half a bucket later: a bucket of the grid takes
        # half of each of the two card buckets it lies across. A first run of
        # 1.0 s throughout against a second that steps from 1.0 to 3.0 s at
        # 30 s: the second run's 10-20 s holds its 5-15 s and 15-25 s halves.
        flat = over_time([1.0] * 6)
        steps = over_time([1.0, 1.0, 1.0, 3.0, 3.0, 3.0], first=5.0, window=60.0)
        found = compare.side_by_side(("steps", steps), ("flat", flat))
        # 0-10 s is not covered by the second run; 10-20 and 20-30 s read 1.0,
        # 30-40 s (25-35 and 35-45 s by halves) 2.0, 40-50 and 50-60 s 3.0.
        self.assertEqual(
            found,
            {
                "runs": ["steps", "flat"],
                "bucket_s": 10.0,
                "of": 6,
                "buckets": 5,
                "lower": 0,
                "higher": 3,
                "median_diff_s": 1.0,
            },
        )

    def test_the_cards_of_two_runs_name_the_buckets(self):
        with tempfile.TemporaryDirectory() as root:
            cards = []
            for name in ("run_tiny_agentic", "run_tiny_other"):
                run = make_run(Path(root) / name[9:], name)
                scorecard.write(scorecard.analyze(run, ladder=False), run.name, run)
                cards.append(f"{name[9:]}={run}")
            result = compare.compare(cards)
        # The two runs are the same run. Its window of 100 s is read in five
        # buckets of 20 s; the card's own begin 2 s later. 20-40 s holds 2
        # requests (0.2 and 1.8 of the first two buckets' 2 each) and 40-60 s
        # 1.1 (0.2 of 2 and 0.9 of 1); 60-80 s holds a tenth of a request, the
        # rest none, and the scrapes do not cover 0-20 s.
        self.assertEqual(
            result["paired"]["ttft_s"],
            {
                "other": {
                    "rounds": [
                        {
                            "runs": ["run_tiny_other", "run_tiny_agentic"],
                            "bucket_s": 20.0,
                            "of": 5,
                            "buckets": 2,
                            "lower": 0,
                            "higher": 0,
                            "median_diff_s": 0.0,
                        }
                    ]
                }
            },
        )
        self.assertEqual(result["paired"]["ttft_s_same"], {})
        self.assertIn(
            "  other round 1 (run_tiny_other against run_tiny_agentic): below in 0 of "
            "2 buckets of 20 s, above in 0 (the larger side 0%); median difference "
            "+0.000 s\n",
            compare.render(result),
        )


if __name__ == "__main__":
    unittest.main()
