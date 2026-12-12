# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The scorecard's HTML page: one file, nothing loaded, the card's numbers."""

import contextlib
import io
import re
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / ".github/scripts/atomesh/observability"
sys.path[:0] = [str(SCRIPTS), str(Path(__file__).resolve().parent)]

from doctor import cli, page, scorecard
from mesh_doctor_run import make_run


class PageTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def charts(self, html: str) -> list:
        """The page's charts, each parsed as XML."""
        found = re.findall(r"<svg.*?</svg>", html, re.DOTALL)
        return [
            ET.fromstring(svg.replace("<svg ", '<svg xmlns:x="x" ', 1)) for svg in found
        ]

    def widths(self, chart) -> list[float]:
        """The length of each bar of a bar chart, from its path."""
        return [
            float(re.match(r"M[\d.]+,[\d.]+h([\d.]+)", path.get("d")).group(1))
            + float(re.search(r"a([\d.]+),", path.get("d")).group(1))
            for path in chart.iter("path")
        ]

    def test_the_command_writes_one_file_that_loads_nothing(self):
        run = make_run(self.root)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["analyze", str(run)]), 0)
        html = (run / "scorecard.html").read_text()
        self.assertTrue(html.startswith("<!doctype html>"))
        for loaded in (
            "<script",
            "<link",
            "<img",
            " src=",
            " href=",
            "@import",
            "url(",
        ):
            self.assertFalse(loaded in html)
        card = scorecard.analyze(run)
        self.assertTrue("<h1>run_tiny_agentic</h1>" in html)
        self.assertTrue("tiny · agentic · atom · m · prefill" in html)
        self.assertTrue(
            "<b>VERDICT</b>capacity is short: L0 - L1 is 10.7 points" in html
        )
        self.assertTrue(f"Thresholds: {card['thresholds']['said']}." in html)
        # The four tiles, the reasons and every number of the card are on the page.
        for value in ("60.0%", "28.57%", "40.0%", "50.0%"):
            self.assertTrue(f'<div class="value">{value}</div>' in html)
        reasons = card["validity"]["reasons"]
        self.assertEqual(html.count("<li>"), len(reasons))
        self.assertTrue(f"Left out, or not to be relied on ({len(reasons)})" in html)
        rows = dict(
            re.findall(r'<tr><td>([\w.]+)</td><td class="n">([^<]+)</td>', html)
        )
        self.assertEqual(rows["cache.L3"], "0.285714")
        self.assertEqual(rows["window.requests"], "5")
        self.assertEqual(rows["cache.L2.references.longest_prefix"], rows["cache.L2"])
        self.assertEqual(len(rows), len(list(page.rows_of(card))))
        self.assertGreater(len(rows), 40)

    def test_the_ladder_is_bars_from_zero_with_the_losses_between(self):
        card = scorecard.analyze(make_run(self.root))
        html = page.render(card, "tiny")
        ladder = self.charts(html)[0]
        texts = [node.text for node in ladder.iter("text")]
        # Tokens a request computes: (280 - reused) / 5 at L0, L1, L2, L3, and the engines' 40.
        for label, after in (
            ("L0 ideal", "24 tokens, 57.14% reused"),
            ("L1 capacity", "30 tokens, 46.43% reused"),
            ("L2 partition", "30 tokens, 46.43% reused"),
            ("L3 routed", "40 tokens, 28.57% reused"),
            ("L5 observed", "40 tokens, 28.57% reused"),
        ):
            self.assertIn(label, texts)
            self.assertIn(after, texts)
        for loss in (
            "capacity loss 10.71 pt",
            "partition loss 0.00 pt",
            "routing loss 17.86 pt",
        ):
            self.assertIn(loss, texts)
        # One axis from zero: a bar's length is its tokens, the longest spans the axis.
        widths = self.widths(ladder)
        self.assertEqual(len(widths), 5)
        for width, tokens in zip(widths, (24, 30, 30, 40, 40)):
            self.assertAlmostEqual(width, 450 * tokens / 40, places=0)
        fills = [path.get("fill") for path in ladder.iter("path")]
        self.assertEqual(fills, ["var(--replayed)"] * 4 + ["var(--measured)"])
        self.assertTrue(
            "Round-robin replay, off this axis: 42 tokens a request, 25.00% reused"
            in html
        )
        # Every bar says its figures and where they come from when pointed at.
        tips = [node.text for node in ladder.iter("title")]
        self.assertEqual(len(tips), 5)
        self.assertIn("(route log: approximate)", tips[3])
        # Without tiers there is no chart of the device tier; with them, on a scale to 100%.
        self.assertFalse("reused in place" in html)
        tiered = scorecard.analyze(make_run(self.root, "tiered", lower_tier_blocks="6"))
        html = page.render(tiered, "tiered")
        self.assertTrue("Prompt tokens reused in place, on the device tier" in html)
        device = self.charts(html)[1]
        share = 100 * tiered["cache"]["L5_gpu"]["value"]
        self.assertAlmostEqual(self.widths(device)[-1], 450 * share / 100, places=0)
        self.assertIn(f"{share:.1f}%", [node.text for node in device.iter("text")])

    def test_levels_that_compute_nothing_still_make_a_chart(self):
        # A card whose every listed level computes 0 tokens a request has no
        # longest bar to scale by: the bars are drawn at their least width.
        card = {
            "cache": {
                "L0": scorecard.number(1.0, 3, "test"),
                "miss_per_request": {"L0": scorecard.number(0.0, 3, "test")},
            }
        }
        (chart,) = self.charts(page.ladder(card))
        self.assertEqual(self.widths(chart), [1.0])

    def test_the_load_over_the_window_is_three_charts_of_one_line(self):
        card = scorecard.analyze(make_run(self.root))
        charts = self.charts(page.render(card, "tiny"))[1:]
        self.assertEqual(len(charts), 2)  # the queue share has no bucket with requests
        idle, imbalance = charts
        self.assertEqual(len(list(idle.iter("polyline"))), 1)
        points = idle.find("polyline").get("points").split()
        self.assertEqual(len(points), 6)
        # 100% at the first scrape and 0% at the second, on an axis from 0 to 100%.
        heights = [float(point.split(",")[1]) for point in points]
        self.assertEqual(heights[:2], [10.0, 150.0])
        self.assertEqual(len(imbalance.find("polyline").get("points").split()), 4)
        html = page.render(card, "tiny")
        self.assertTrue("Not enough scrapes for a line." in html)
        for title in (
            "Idle-while-waiting share",
            "Imbalance, max / mean",
            "Queue share of TTFT",
        ):
            self.assertTrue(f"<h2>{title}</h2>" in html)
        self.assertTrue("50.0% over the window" in html)
        self.assertTrue("P90 2.00 over the window" in html)
        # A card without scrapes of the engines has no charts of the load.
        bare = scorecard.analyze(make_run(self.root, "bare", engine=False))
        self.assertFalse("Idle-while-waiting share" in page.render(bare, "bare"))

    def test_text_of_the_run_is_escaped(self):
        card = scorecard.analyze(make_run(self.root, scene="a<b>&c"), ladder=False)
        html = page.render(card, "x<y")
        self.assertTrue("a&lt;b&gt;&amp;c · agentic" in html)
        self.assertTrue("<h1>x&lt;y</h1>" in html)
        self.assertFalse("a<b>" in html)


if __name__ == "__main__":
    unittest.main()
