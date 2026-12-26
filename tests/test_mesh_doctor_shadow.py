# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`doctor analyze`: what a shadow policy would have done differently."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / ".github/scripts/atomesh/observability"
sys.path[:0] = [str(SCRIPTS), str(Path(__file__).resolve().parent)]

from doctor import page, records, rundir, scorecard, shadow
from mesh_doctor_run import (
    SHADOW,
    SHADOW_FIRST,
    SHADOW_LAST,
    U0,
    U1,
    count_shadow,
    make_run,
    write_decisions,
)

REAL = Path(__file__).resolve().parent / "fixtures/mesh_doctor"
REAL /= "run_pd-shadow_dp_sticky-shadow-agentic"
STRANGER = "http://p:1@9"


def said(card: dict) -> list:
    """What the card's validity says of its shadow section."""
    return [r for r in card["validity"]["reasons"] if r.startswith("shadow")]


def squeezed(text: str) -> list:
    return [" ".join(line.split()) for line in text.splitlines()]


class ShadowTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.count = 0

    def assertNumber(self, node: dict, value: float, n: int | None = None):
        self.assertAlmostEqual(node["value"], value, places=9, msg=node["source"])
        if n is not None:
            self.assertEqual(node["n"], n, node["source"])

    def run_of(
        self,
        picks: dict | None = SHADOW,
        counter: tuple | None = (SHADOW_FIRST, SHADOW_LAST),
        edit=None,
        **config,
    ) -> Path:
        """The tiny run with a shadow's picks in its records and the router's
        count of them in its scrapes; `edit` changes the record's rows."""
        self.count += 1
        run = make_run(self.root / str(self.count), **config)
        path = write_decisions(run, shadow=picks)
        if edit is not None:
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            rows = edit(rows) or rows
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        if counter is not None:
            count_shadow(run, *counter)
        return run

    def card(self, *how, **config) -> dict:
        return scorecard.analyze(self.run_of(*how, **config))

    def test_the_section_is_there_only_with_the_shadows_picks(self):
        # The router's counter alone, without a pick in the rows, makes no section.
        plain = self.card(None)
        self.assertNotIn("shadow", plain)
        self.assertEqual(said(plain), [])
        self.assertEqual(shadow.lines(plain), [])
        card = self.card()
        self.assertEqual(
            list(card)[11:14],
            ["overhead", "shadow", "series"],
            "after the live numbers",
        )
        section = card["shadow"]
        self.assertEqual(
            (section["policy"], section["live_policy"]), ("prefix_hash", "agentic")
        )
        self.assertNumber(section["selections"], 5, 5)
        self.assertEqual(
            section["selections"]["source"],
            "prefill decision rows of the window's requests that carry a shadow object",
        )
        self.assertEqual(said(card), [])
        # Only a few of the rows have the object: the others are not selections of it.
        some = self.card({r: SHADOW[r] for r in ("w1", "r2", "r4")})
        self.assertNumber(some["shadow"]["selections"], 2, 2)

    def test_whom_the_shadow_picked_against_the_live_policys_unit(self):
        agreement = self.card()["shadow"]["agreement"]
        # The last attempt of each request of the window: r1 on its unit, r2,
        # r3 and r5 elsewhere, r4 nowhere.
        for name, share, count in (
            ("agreed", 0.2, 1),
            ("other_target", 0.6, 3),
            ("no_pick", 0.2, 1),
        ):
            self.assertNumber(agreement[name], share, count)
        self.assertIn(
            "the shadow picked the unit the live policy selected; n is their number",
            agreement["agreed"]["source"],
        )
        self.assertIn("picked another unit", agreement["other_target"]["source"])
        self.assertIn("picked no unit", agreement["no_pick"]["source"])
        # Within each branch, the largest first: of the live policy (r1, r3 and
        # r5 are its hits), then of the shadow.
        expected = {
            "by_live_branch": {
                "hit": ((1 / 3, 1), (2 / 3, 2), (0, 0)),
                "relocate": ((0, 0), (1, 1), (0, 0)),
                "miss": ((0, 0), (0, 0), (1, 1)),
            },
            "by_shadow_branch": {
                "ring_hit": ((1 / 3, 1), (2 / 3, 2), (0, 0)),
                "load_balance_walk": ((0, 0), (1, 1), (0, 0)),
                "no_tokens": ((0, 0), (0, 0), (1, 1)),
            },
        }
        for key, branches in expected.items():
            self.assertEqual(list(agreement[key]), list(branches))
            for branch, cells in branches.items():
                self.assertEqual(list(agreement[key][branch]), list(shadow.OUTCOMES))
                for name, (share, count) in zip(shadow.OUTCOMES, cells):
                    self.assertNumber(agreement[key][branch][name], share, count)
        source = agreement["by_live_branch"]["hit"]["agreed"]["source"]
        self.assertIn("whose branch by the live policy's count is hit", source)
        source = agreement["by_shadow_branch"]["ring_hit"]["agreed"]["source"]
        self.assertIn("whose branch by the shadow's count is ring_hit", source)

        def unnamed(rows):
            for row in rows:
                if row.get("request_id") == "r2" and row.get("pool") == "prefill":
                    del row["shadow"]["branch"], row["branch"]

        agreement = self.card(SHADOW, None, unnamed)["shadow"]["agreement"]
        for key in ("by_live_branch", "by_shadow_branch"):
            self.assertNumber(agreement[key]["unnamed"]["other_target"], 1.0, 1)

    def test_the_rows_are_set_against_the_routers_own_count(self):
        card = self.card()
        # Of the six selections the router counted after its first scrape of
        # the window: r3's first attempt, where the shadow agreed, among them.
        counter = card["shadow"]["agreement"]["counter"]
        for name, share, count in (
            ("agreed", 1 / 3, 2),
            ("other_target", 1 / 2, 3),
            ("no_pick", 1 / 6, 1),
        ):
            self.assertNumber(counter[name], share, count)
        self.assertEqual(
            counter["agreed"]["source"],
            "growth of mesh_route_shadow_total{pool=prefill} between the router's first and "
            "last scrape of the window; n is its count",
        )
        self.assertEqual(said(card), [])

        def late(rows):
            # Written out of the order of their times, as two files of a router are read.
            ordered = sorted(rows[1:-1], key=lambda row: row.get("request_id") != "r4")
            return [rows[0], *ordered, rows[-1]]

        def decode_too(rows):
            for row in rows:
                if row.get("pool") == "decode":
                    row["shadow"] = {"policy": "prefix_hash", "branch": "ring_hit"}

        # Another pool's count beside it in the router's scrapes changes nothing.
        run = self.run_of()
        path = run / "metrics/router.prom"
        mine = 'mesh_route_shadow_total{pool="prefill",outcome="agreed"} 2\n'
        other = 'mesh_route_shadow_total{pool="decode",outcome="agreed"} 40\n'
        self.assertEqual(path.read_text().count(mine), 5)
        path.write_text(path.read_text().replace(mine, mine + other))
        again = scorecard.analyze(run)
        self.assertEqual(again["shadow"], card["shadow"])
        self.assertEqual(said(again), [])

        for how in (
            # A last scrape taken before r5 was selected: the rows up to there.
            (SHADOW, (SHADOW_FIRST, {"agreed": 2, "other_target": 3, "no_pick": 1})),
            (SHADOW, (SHADOW_FIRST, SHADOW_LAST), late),
            # Only the pool's own rows are the counter's.
            (SHADOW, (SHADOW_FIRST, SHADOW_LAST), decode_too),
        ):
            self.assertEqual(said(self.card(*how)), [])
        more = {"agreed": 3, "other_target": 4, "no_pick": 1}
        card = self.card(SHADOW, (SHADOW_FIRST, more))
        self.assertEqual(
            said(card),
            [
                (
                    "shadow.agreement: the decision rows do not count what the router's "
                    "mesh_route_shadow_total counts over the window's scrapes (agreed 2 against 3, "
                    "other_target 3 against 3, no_pick 1 against 1; 7 rows in all, the counter at 8): "
                    "the counter also has selections that were made again before a dispatch, that "
                    "selected no unit, or of requests the capture left out"
                )
            ],
        )
        self.assertNumber(card["shadow"]["agreement"]["counter"]["agreed"], 3 / 7, 3)
        card = self.card(SHADOW, None)
        self.assertEqual(
            said(card),
            [
                (
                    "shadow.agreement.counter: no mesh_route_shadow_total in the router's scrapes: "
                    "the rows' outcomes are not checked against the router's own count"
                )
            ],
        )
        self.assertNotIn("counter", card["shadow"]["agreement"])
        card = self.card(SHADOW, (SHADOW_LAST, SHADOW_LAST))
        self.assertEqual(
            said(card),
            [
                (
                    "shadow.agreement.counter: mesh_route_shadow_total did not grow between the "
                    "window's first and last scrape"
                )
            ],
        )
        self.assertNotIn("counter", card["shadow"]["agreement"])

        # The same router's scrapes in a second file (the client's export of
        # the router's endpoint beside the run's own scrapes): the sum of the
        # two is not set against the rows, and the card names the files.
        run = self.run_of()
        twin = run / "metrics/router-export.prom"
        twin.write_text((run / "metrics/router.prom").read_text())
        card = scorecard.analyze(run)
        self.assertEqual(
            said(card),
            [
                (
                    "shadow.agreement.counter: metrics/ has 2 files of router scrapes: the rows' "
                    "outcomes are not checked against the sum of their mesh_route_shadow_total"
                )
            ],
        )
        self.assertNotIn("counter", card["shadow"]["agreement"])
        self.assertIn(
            "metrics: 2 files hold a router's mesh_ series (router-export, router): their "
            "counters are added, as those of 2 routers. Two files of one router's scrapes count "
            "each of its selections twice: keep one of them",
            card["validity"]["reasons"],
        )
        twin.unlink()
        self.assertEqual(
            scorecard.analyze(run)["validity"]["reasons"],
            self.card()["validity"]["reasons"],
        )

        def sampled(rows):
            rows[0]["capture"]["sample"] = 0.5

        card = self.card(SHADOW, (SHADOW_FIRST, more), sampled)
        self.assertEqual(
            said(card),
            [
                (
                    "shadow.agreement.counter: the capture sampled 0.5 of the sessions: its rows "
                    "are not counted against the router's counter, which counts every selection"
                )
            ],
        )
        self.assertNumber(card["shadow"]["agreement"]["counter"]["agreed"], 3 / 7, 3)

    def test_one_step_ahead_on_the_caches_the_live_placements_left(self):
        step = self.card()["shadow"]["one_step"]
        # r1 on its own unit; r2 and r5 would have found blocks 1 and 2 on the
        # other, r3 would have left two of its four: + 20 - 20 + 20 tokens,
        # over the 20 + 40 + 10 + 70 these four computed on their own units.
        self.assertNumber(step["tokens_saved"], 20, 4)
        self.assertNumber(step["tokens_saved_per_request"], 5, 4)
        self.assertNumber(step["share_of_computed"], 20 / 140, 4)
        self.assertNumber(step["agreed"]["tokens_saved"], 0, 1)
        self.assertNumber(step["agreed"]["tokens_saved_per_request"], 0, 1)
        self.assertNumber(step["agreed"]["share_of_computed"], 0, 1)
        apart = step["other_target"]
        self.assertNumber(apart["tokens_saved"], 20, 3)
        self.assertNumber(apart["tokens_saved_per_request"], 20 / 3, 3)
        self.assertNumber(apart["share_of_computed"], 20 / 120, 3)
        self.assertNumber(apart["reuses_more"], 2 / 3, 2)
        self.assertNumber(apart["reuses_less"], 1 / 3, 1)
        self.assertEqual(
            list(apart["by_shadow_branch"]), ["ring_hit", "load_balance_walk"]
        )
        self.assertNumber(apart["by_shadow_branch"]["ring_hit"]["tokens_saved"], 40, 2)
        self.assertNumber(
            apart["by_shadow_branch"]["load_balance_walk"]["tokens_saved"], -20, 1
        )
        # Every number says in its source what the comparison is not.
        self.assertEqual(step["said"], shadow.ONE_STEP)
        self.assertIn("not what a run under the shadow policy gives", shadow.ONE_STEP)
        self.assertIn("with the shadow as the live policy", shadow.ONE_STEP)
        for node in (
            step["tokens_saved"],
            step["tokens_saved_per_request"],
            step["share_of_computed"],
            apart["tokens_saved"],
            apart["reuses_more"],
            apart["reuses_less"],
            apart["by_shadow_branch"]["ring_hit"]["tokens_saved"],
        ):
            self.assertTrue(node["source"].endswith(shadow.ALONE), node["source"])
        self.assertIn("one step ahead, each pick followed alone: not", shadow.ALONE)
        self.assertTrue(
            step["tokens_saved"]["source"].startswith(
                "sum, the requests with a pick of the shadow: prompt tokens a request would "
                "have reused on the unit the shadow picked, less those it reused on its own unit"
            )
        )
        self.assertTrue(
            step["share_of_computed"]["source"].startswith(
                "over the prompt tokens these requests computed on their own units, the requests"
            )
        )
        self.assertIn("picked another unit", apart["tokens_saved"]["source"])
        self.assertIn("agreed (none to save)", step["agreed"]["tokens_saved"]["source"])
        self.assertIn("by its branch ring_hit", str(apart["by_shadow_branch"]))

    def test_requests_that_cannot_be_set_against_their_own_unit(self):
        def chosen_elsewhere(rows):
            for row in rows:
                if row.get("pool") == "prefill" and row["request_id"] in ("r4", "r5"):
                    row["chosen"] = U1

        # The live policy selected u1 for r5, where the shadow agrees, and DP
        # rank mapping sent it to u0: the shadow's pick would have been moved
        # too. r4 went the same way, but there the shadow picked no one.
        card = self.card(SHADOW, None, chosen_elsewhere)
        self.assertNumber(card["shadow"]["agreement"]["agreed"], 0.4, 2)
        self.assertNumber(card["shadow"]["one_step"]["tokens_saved"], 0, 3)
        self.assertNumber(
            card["shadow"]["one_step"]["other_target"]["tokens_saved"], 0, 2
        )
        self.assertEqual(
            said(card)[1:],
            [
                (
                    "shadow.one_step: 1 requests were sent to another unit than the live policy "
                    "selected (DP rank mapping): where the shadow's pick would have been sent is not "
                    "recorded, they are left out"
                )
            ],
        )
        self.assertEqual(
            shadow.picks(
                records.read(self.run_of(SHADOW, None, chosen_elsewhere)),
                [{"request_id": r} for r in ("w1", "r1", "r3", "r4", "r5", "none")],
                "prefill",
            ),
            {"w1": U1, "r1": U0, "r3": U0},
        )
        # A unit config.md does not name is in no cache of the replay.
        card = self.card(SHADOW | {"r5": ("ring_hit", STRANGER)}, None)
        self.assertNumber(card["shadow"]["agreement"]["other_target"], 0.6, 3)
        self.assertNumber(card["shadow"]["one_step"]["tokens_saved"], 0, 3)
        self.assertEqual(
            said(card)[1:],
            [
                (
                    "shadow.one_step: 1 requests with a pick of the shadow are not in the replay "
                    "(no block chain, or a unit that is not one of config.md's): they are left out"
                )
            ],
        )
        nowhere = {request: ("no_tokens", None) for request in SHADOW}
        card = self.card(nowhere, None)
        self.assertNumber(card["shadow"]["agreement"]["no_pick"], 1.0, 5)
        self.assertNotIn("one_step", card["shadow"])
        self.assertNotIn("load", card["shadow"])
        self.assertEqual(
            said(card)[1:],
            [
                "shadow.one_step: no request with a pick of the shadow was replayed",
                "shadow.load: the shadow picked another unit on no selection of the window",
            ],
        )
        # Without the replay of the router's placements there is nothing to look at.
        card = self.card(SHADOW, None, None, units=None)
        self.assertNotIn("one_step", card["shadow"])
        self.assertEqual(
            said(card)[1:],
            [
                (
                    "shadow.one_step: needs the replay of the router's placements (L3): "
                    "config.md has no units"
                )
            ],
        )
        card = scorecard.analyze(self.run_of(SHADOW, None), ladder=False)
        self.assertEqual(
            said(card)[1:],
            [
                (
                    "shadow.one_step: needs the replay of the router's placements (L3): the "
                    "replay was not asked for"
                )
            ],
        )
        self.assertNumber(card["shadow"]["agreement"]["agreed"], 0.2, 1)

        def no_chains(rows):
            for row in rows:
                row.pop("blocks", None)
                row.pop("hash", None)

        card = self.card(SHADOW, None, no_chains, chains=False)
        self.assertEqual(
            said(card)[1:],
            [
                (
                    "shadow.one_step: needs the replay of the router's placements (L3): no "
                    "block chains of the requests"
                )
            ],
        )

    def test_the_load_of_the_unit_the_shadow_picked(self):
        load = self.card()["shadow"]["load"]
        # Where it picked another unit: r2's has 5 requests against 0 and 0
        # tokens in flight against 20, r3's is idle beside a busy one, r5's
        # two are both idle.
        for key, shares in (
            ("active", {"busier": (1 / 3, 1), "idler": (1 / 3, 1), "same": (1 / 3, 1)}),
            (
                "inflight_prefill",
                {"busier": (0, 0), "idler": (2 / 3, 2), "same": (1 / 3, 1)},
            ),
        ):
            self.assertEqual(list(load[key]), list(shares))
            for name, (share, count) in shares.items():
                self.assertNumber(load[key][name], share, count)
        self.assertIn(
            "that unit had more than the live policy's requests in flight (`active` of the "
            "row's candidates)",
            load["active"]["busier"]["source"],
        )
        self.assertIn(
            "fewer than the live policy's prefill tokens in flight (`inflight_prefill`",
            load["inflight_prefill"]["idler"]["source"],
        )
        self.assertIn("as many as", load["active"]["same"]["source"])

        def unloaded(rows):
            for row in rows:
                for candidate in row.get("candidates", ()):
                    del candidate["active"]
                if row.get("request_id") == "r2" and row.get("pool") == "prefill":
                    # Without the shadow's unit: nothing to set the live one against.
                    del row["candidates"][0]

        card = self.card(SHADOW, None, unloaded)
        self.assertNotIn("active", card["shadow"]["load"])
        self.assertNumber(card["shadow"]["load"]["inflight_prefill"]["idler"], 0.5, 1)
        self.assertNumber(card["shadow"]["load"]["inflight_prefill"]["same"], 0.5, 1)
        self.assertEqual(
            said(card)[-1],
            "shadow.load.active: the candidates of the rows carry no `active`",
        )

        def sent_elsewhere(rows):
            for row in rows:
                if row.get("request_id") == "r2" and row.get("pool") == "prefill":
                    row["dispatched"] = U0

        # The unit the live policy selected is the one compared, wherever DP
        # rank mapping sent the request: r2's is u1, and the shadow's u0 busier.
        load = self.card(SHADOW, None, sent_elsewhere)["shadow"]["load"]
        self.assertNumber(load["active"]["busier"], 1 / 3, 1)
        self.assertNumber(load["active"]["same"], 1 / 3, 1)
        self.assertNumber(load["inflight_prefill"]["idler"], 2 / 3, 2)

    def test_a_candidate_without_unit_has_no_units_load(self):
        """The README's table of `candidates`: without `unit` a candidate
        matches no unit, also not the live unit of a row that names none."""

        def nameless(rows):
            for row in rows:
                if row.get("request_id") == "r5" and row.get("pool") == "prefill":
                    del row["chosen"]
                    del row["candidates"][0]["unit"]  # u0, where r5 went

        # The shadow's unit for r5 is still another one, but the load of the
        # live policy's is not known: r2 (busier, fewer tokens in flight) and
        # r3 (idler, fewer tokens in flight) are what is left to compare.
        load = self.card(SHADOW, None, nameless)["shadow"]["load"]
        for key, shares in (
            ("active", {"busier": (0.5, 1), "idler": (0.5, 1), "same": (0, 0)}),
            ("inflight_prefill", {"busier": (0, 0), "idler": (1, 2), "same": (0, 0)}),
        ):
            for name, (share, count) in shares.items():
                self.assertNumber(load[key][name], share, count)

    def test_the_section_needs_no_candidate_a_cut_row_leaves_out(self):
        third = {"unit": STRANGER, "healthy": True, "active": 9}
        third |= {"inflight_prefill": 500, "gpu": 0, "cost": 9000.0}

        def wide(rows):
            for row in rows:
                if row.get("pool") == "prefill":
                    row["candidates"].append(dict(third))

        def narrow(rows):
            for row in rows:
                if row.get("pool") == "prefill":
                    row["candidates_total"] = 3

        # The live policy's unit and the shadow's pick are always listed: the
        # section of rows cut to them is that of the rows with every candidate.
        full, part = self.card(SHADOW, None, wide), self.card(SHADOW, None, narrow)
        self.assertEqual(part["shadow"], full["shadow"])
        self.assertEqual(said(part), said(full))
        self.assertNumber(part["shadow"]["load"]["active"]["busier"], 1 / 3, 1)
        self.assertNumber(part["shadow"]["one_step"]["tokens_saved"], 20, 4)

    def test_a_request_recorded_without_its_chain_is_not_compared(self):
        run = make_run(self.root / "bare", chains=False)
        write_decisions(run, shadow=SHADOW, untokenized=("r5",))
        card = scorecard.analyze(run)
        without = "1 of the window's 5 requests were recorded without their chain"
        # Its pick counts for the agreement and for the load, which need no chain.
        self.assertNumber(card["shadow"]["agreement"]["other_target"], 0.6, 3)
        self.assertNumber(card["shadow"]["load"]["active"]["same"], 1 / 3, 1)
        self.assertNotIn("one_step", card["shadow"])
        self.assertEqual(
            said(card)[1:],
            [
                (
                    "shadow.one_step: needs the replay of the router's placements (L3): "
                    f"{without}: L3 needs the chain of every request"
                )
            ],
        )
        # Where L3 is replayed all the same, the others are compared: + 20 - 20.
        with mock.patch.object(scorecard, "MIN_JOINED", 0.7):
            card = scorecard.analyze(run)
        self.assertNumber(card["shadow"]["one_step"]["tokens_saved"], 0, 3)
        self.assertEqual(
            said(card)[1:],
            [
                (
                    "shadow.one_step: 1 requests with a pick of the shadow are not in the "
                    "replay (no block chain, or a unit that is not one of config.md's): they "
                    "are left out"
                )
            ],
        )

    def test_nothing_of_the_section_is_in_the_verdict_or_the_live_numbers(self):
        plain = self.card(None, None)
        self.assertTrue(plain["validity"]["ok"])
        self.assertTrue(plain["verdict"].startswith("capacity is short"))
        more = {"agreed": 9, "other_target": 4, "no_pick": 1}
        for counter in ((SHADOW_FIRST, SHADOW_LAST), (SHADOW_FIRST, more), None):
            card = self.card(SHADOW, counter)
            self.assertEqual(
                len(said(card)), 0 if counter == (SHADOW_FIRST, SHADOW_LAST) else 1
            )
            reasons = [r for r in card["validity"]["reasons"] if r not in said(card)]
            self.assertEqual(reasons, plain["validity"]["reasons"])
            self.assertEqual(card["validity"]["ok"], plain["validity"]["ok"])
            self.assertEqual(card["verdict"], plain["verdict"])
            for key in plain:
                if key != "validity":
                    self.assertEqual(card[key], plain[key], key)
            self.assertEqual(set(card) - set(plain), {"shadow"})

    def test_the_text_and_the_page_say_what_the_comparison_is_not(self):
        run = self.run_of()
        card = scorecard.analyze(run)
        text = scorecard.write(card, run.name, run)
        lines = squeezed(text)
        at = lines.index(squeezed(f"thresholds {card['thresholds']['said']}")[0])
        self.assertEqual(
            lines[at + 1 : at + 9],
            [
                (
                    "shadow prefix_hash beside agentic, 5 selections: agreed / other unit / no pick "
                    "20.0% / 60.0% / 20.0% the router's counter counts the same"
                ),
                "agreed, by the live policy's branch: hit 33.3% of 3, relocate 0.0% of 1, miss 0.0% of 1",
                (
                    "agreed, by the shadow's branch: ring_hit 33.3% of 3, load_balance_walk 0.0% of 1, "
                    "no_tokens 0.0% of 1"
                ),
                (
                    "one step ahead, prefill tokens the shadow's picks would have saved (or cost) had "
                    "each been followed alone: saved 5 a request, 14.29% of those computed; where it "
                    "picked another unit saved 20 on 3, by its branch: ring_hit saved 40 on 2, "
                    "load_balance_walk cost 20 on 1"
                ),
                shadow.ONE_STEP,
                (
                    "the other unit it picked, by requests in flight: busier / idler / as busy "
                    "33.3% / 33.3% / 33.3%"
                ),
                (
                    "the other unit it picked, by prefill tokens in flight: busier / idler / as busy "
                    "0.0% / 66.7% / 33.3%"
                ),
                "left out, or not to be relied on:",
            ],
        )
        self.assertTrue(text.splitlines()[at + 1].startswith("shadow  prefix_hash"))
        self.assertTrue(text.splitlines()[at + 2].startswith("        agreed, by"))
        html = (run / "scorecard.html").read_text()
        panel = html[html.index("<h2>Shadow policy: prefix_hash beside agentic</h2>") :]
        panel = panel[: panel.index("</div>", panel.index("</table>")) + 6]
        self.assertTrue(
            "A shadow policy is asked beside the live one and decides nothing. Nothing of "
            "this panel is in the verdict. Against the rows: the router&#x27;s counter counts "
            "the same.</div>" in panel
        )
        for row in (
            "<tr><th>Selections</th><th>n</th><th>Agreed</th><th>Other unit</th><th>No pick</th></tr>",
            (
                '<tr><td>every selection</td><td class="n">5</td><td class="n">20.0%</td>'
                '<td class="n">60.0%</td><td class="n">20.0%</td></tr>'
            ),
            (
                '<tr><td>live branch hit</td><td class="n">3</td><td class="n">33.3%</td>'
                '<td class="n">66.7%</td><td class="n">0.0%</td></tr>'
            ),
            (
                '<tr><td>shadow&#x27;s branch no_tokens</td><td class="n">1</td><td class="n">0.0%</td>'
                '<td class="n">0.0%</td><td class="n">100.0%</td></tr>'
            ),
        ):
            self.assertTrue(row in panel, row)
        self.assertEqual(panel.count("<tr>"), 8)
        # The comparison and what it is not, one after the other.
        saved = panel.index(
            "<li>one step ahead, prefill tokens the shadow&#x27;s picks would"
        )
        self.assertTrue(
            panel.index(f"<li>{shadow.ONE_STEP.replace(chr(39), '&#x27;')}</li>")
            > saved
        )
        self.assertEqual(panel.count("<li>"), 4)
        self.assertTrue(html.index("Shadow policy:") < html.index("Left out, or not"))
        self.assertTrue("<td>shadow.one_step.tokens_saved</td>" in html)
        # A cost reads as one; a difference with the counter is pointed at.
        # r2 and r5 on their own units: r3 alone is elsewhere, and loses 20.
        more = {"agreed": 3, "other_target": 4, "no_pick": 1}
        dear = SHADOW | {"r2": ("ring_hit", U1), "r5": ("ring_hit", U0)}
        card = self.card(dear, (SHADOW_FIRST, more))
        lines = squeezed("\n".join(shadow.lines(card)))
        self.assertTrue(
            lines[0].endswith(
                "60.0% / 20.0% / 20.0% not checked against the router's counter, or not the "
                "same: see below"
            )
        )
        self.assertTrue(
            lines[3].endswith(
                "followed alone: cost 5 a request, 14.29% of those computed; where it picked "
                "another unit cost 20 on 1, by its branch: load_balance_walk cost 20 on 1"
            )
        )
        self.assertTrue(
            "Against the rows: not checked against the router&#x27;s counter, or not the same: "
            "see below.</div>" in page.render(card, "x")
        )
        # Without a pick that can be compared the text has the agreement alone.
        nowhere = {request: ("no_tokens", None) for request in SHADOW}
        card = self.card(nowhere, None)
        self.assertEqual(len(shadow.lines(card)), 3)
        self.assertEqual(page.shadow_panel(card).count("<li>"), 0)
        plain = self.card(None, None)
        self.assertEqual(page.shadow_panel(plain), "")
        self.assertFalse("Shadow policy" in page.render(plain, "x"))
        self.assertFalse("shadow" in scorecard.render(plain, "x"))


class RealShadowTest(unittest.TestCase):
    """The first eight seconds of a run the router recorded: chats to 8
    prefill and 8 decode virtual workers under `dp_sticky`, with `agentic`
    as the shadow prefill policy deciding by the KV event index. Its 154
    requests, the scrapes of the router and of the prefill workers up to its
    fifth, the block hashes renumbered."""

    @classmethod
    def setUpClass(cls):
        cls.card = scorecard.analyze(REAL)
        cls.records = records.read(REAL)
        cls.requests = rundir.read_requests(REAL)

    def counts(self, cell: dict) -> tuple:
        return tuple(cell[name]["n"] for name in shadow.OUTCOMES)

    def test_the_rows_count_what_the_router_counted(self):
        card = self.card
        self.assertTrue(card["validity"]["ok"], card["validity"]["reasons"])
        self.assertEqual(said(card), [])
        section = card["shadow"]
        self.assertEqual(
            (section["policy"], section["live_policy"]), ("agentic", "dp_sticky")
        )
        self.assertEqual(section["selections"]["n"], 154)
        agreement = section["agreement"]
        self.assertEqual(self.counts(agreement), (134, 20, 0))
        self.assertEqual(self.counts(agreement["counter"]), (134, 20, 0))
        # Established sessions agree, as both policies keep a session where its
        # prefix is; a new session goes where the live policy's count of the
        # sessions sends it, or where the index finds its first blocks.
        self.assertEqual(
            {b: self.counts(cell) for b, cell in agreement["by_live_branch"].items()},
            {"hit": (130, 1, 0), "new": (2, 19, 0), "inherit": (2, 0, 0)},
        )
        self.assertEqual(
            {b: self.counts(cell) for b, cell in agreement["by_shadow_branch"].items()},
            {"hit": (134, 17, 0), "miss": (0, 2, 0), "relocate": (0, 1, 0)},
        )

    def test_one_step_ahead_is_what_the_records_themselves_say(self):
        card, read = self.card, self.records
        step = card["shadow"]["one_step"]
        self.assertEqual(
            (step["tokens_saved"]["value"], step["tokens_saved"]["n"]), (7680, 154)
        )
        self.assertAlmostEqual(step["tokens_saved_per_request"]["value"], 7680 / 154)
        self.assertEqual(step["agreed"]["tokens_saved"]["value"], 0)
        apart = step["other_target"]
        self.assertEqual(
            (apart["reuses_more"]["n"], apart["reuses_less"]["n"]), (12, 1)
        )
        self.assertEqual(
            {
                branch: (cell["tokens_saved"]["value"], cell["tokens_saved"]["n"])
                for branch, cell in apart["by_shadow_branch"].items()
            },
            {"hit": (16896, 17), "miss": (0, 2), "relocate": (-9216, 1)},
        )
        # The replay of the router's placements reuses, request by request, what
        # the prefill workers counted: their sum is the end rows'.
        prompt = sum(r["prompt_tokens"] for r in self.requests)
        counted = sum(
            read.ends[r["request_id"]]["engine_cached_tokens"] for r in self.requests
        )
        self.assertAlmostEqual(
            card["cache"]["L3"]["value"], counted / prompt, places=12
        )
        self.assertAlmostEqual(
            step["share_of_computed"]["value"], 7680 / (prompt - counted), places=12
        )
        # And what a request would have reused on the shadow's unit is what the
        # shadow's own index said: `agentic`'s cost of an idle unit is the
        # prompt tokens it would not reuse there (agentic_cost.md).
        saved = 0
        for request in self.requests:
            leg = read.legs[request["request_id"]]["prefill"]
            if shadow.outcome(leg) != "other_target":
                continue
            picked = next(
                c for c in leg["candidates"] if c["unit"] == leg["shadow"]["chosen"]
            )
            self.assertEqual((picked["active"], picked["inflight_prefill"]), (0, 0))
            held = leg["prompt_tokens"] - leg["shadow"]["cost_shadow"]
            saved += held - read.ends[request["request_id"]]["engine_cached_tokens"]
        self.assertEqual(saved, apart["tokens_saved"]["value"])

    def test_the_one_relocation_goes_to_an_idler_unit(self):
        load = self.card["shadow"]["load"]
        for key in ("active", "inflight_prefill"):
            self.assertEqual(
                tuple(load[key][name]["n"] for name in ("busier", "idler", "same")),
                (0, 1, 19),
                key,
            )
        text = "\n".join(squeezed(scorecard.render(self.card, REAL.name)))
        self.assertIn(
            "followed alone: saved 50 a request, 3.22% of those computed; where it picked "
            "another unit saved 7,680 on 20, by its branch: hit saved 16,896 on 17, miss saved "
            "0 on 2, relocate cost 9,216 on 1",
            text,
        )


if __name__ == "__main__":
    unittest.main()
