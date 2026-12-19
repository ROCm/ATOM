# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`doctor analyze` with the router's decision records, and on files of a
run directory that cannot be read."""

import contextlib
import gzip
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / ".github/scripts/atomesh/observability"
sys.path[:0] = [str(SCRIPTS), str(Path(__file__).resolve().parent)]

from doctor import cli, records, rundir, scorecard, shadow
from mesh_doctor_run import PROMPT, REQUESTS, U0, U1, make_run, write_decisions


class FormatTest(unittest.TestCase):
    """The README's section on the decision records is the specification of
    what the readers take: its tables and its example are held to each other,
    and the readers to the example."""

    @classmethod
    def setUpClass(cls):
        text = (SCRIPTS / "doctor/README.md").read_text()
        cls.section = text.split("#### What is read\n")[1].split(
            "#### How the rows are used\n"
        )[0]

    def table(self, title: str) -> dict:
        """key -> (type, meaning, without it) of the table under `title`."""
        body = self.section.split(f"\n{title}")[1].split("\n\n", 2)[1]
        rows = {}
        for line in body.splitlines()[2:]:
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            self.assertEqual(len(cells), 4, line)
            for key in re.findall(r"`([^`]+)`", cells[0]):
                rows[key] = cells[1:]
        return rows

    def example(self) -> list[dict]:
        block = self.section.split("#### Example\n")[1].split("```json\n")[1]
        return [json.loads(line) for line in block.split("```")[0].splitlines()]

    def test_the_tables_say_type_and_absence_of_every_key(self):
        for title in (
            "`meta`:",
            "`decision`, one per",
            "Each of `candidates`:",
            "`shadow` (rows",
            "`end`, one per",
            "`stats`:",
        ):
            rows = self.table(title)
            self.assertTrue(rows, title)
            for key, (kind, _, without) in rows.items():
                with self.subTest(title=title, key=key):
                    self.assertRegex(
                        kind, r"^(string|integer|number|boolean|object|array)"
                    )
                    self.assertTrue(without)

    def test_the_example_lists_its_candidates_as_the_section_says(self):
        """`candidates_total` is only on a row that lists a part of what its
        policy weighed, and such a row lists as many as the capture lets it."""
        rows = self.example()
        most = rows[0]["capture"]["max_candidates"]
        self.assertGreater(most, 0)
        decisions = [row for row in rows if row["row"] == "decision"]
        self.assertTrue([row for row in decisions if "candidates_total" in row])
        self.assertTrue([row for row in decisions if "candidates_total" not in row])
        for row in decisions:
            listed = len(row["candidates"])
            with self.subTest(request=row["request_id"], pool=row["pool"]):
                self.assertLessEqual(listed, most)
                if "candidates_total" in row:
                    self.assertEqual(listed, most)
                    self.assertGreater(row["candidates_total"], most)
        said = " ".join(
            (SCRIPTS / "doctor/README.md")
            .read_text()
            .split("#### How the rows are used\n")[1]
            .split()
        )
        self.assertIn(
            "A row that lists a part of them lists as many as it may and says how many "
            "there were, with `candidates_total`; a row that lists them all has no "
            "`candidates_total`.",
            said,
        )

    def test_the_tables_name_the_branch_of_a_row_without_one(self):
        for title, key in (
            ("`decision`, one per", "branch"),
            ("`shadow` (rows", "shadow.branch"),
        ):
            with self.subTest(key):
                self.assertIn(
                    f"under the branch `{records.UNNAMED}`", self.table(title)[key][2]
                )

    def test_the_example_has_the_keys_of_the_tables_and_no_other(self):
        rows = self.example()
        kinds = [row["row"] for row in rows]
        self.assertEqual((kinds[0], kinds[-1]), ("meta", "stats"))

        def keys_of(kind: str, leave: tuple = ()) -> set:
            found = set().union(*(row for row in rows if row["row"] == kind))
            return found - {"row", *leave}

        decisions = [row for row in rows if row["row"] == "decision"]
        self.assertEqual(keys_of("decision"), set(self.table("`decision`, one per")))
        self.assertEqual(
            set().union(*(c for row in decisions for c in row["candidates"])),
            set(self.table("Each of `candidates`:")),
        )
        self.assertEqual(
            {f"shadow.{key}" for row in decisions for key in row.get("shadow", ())},
            set(self.table("`shadow` (rows")),
        )
        self.assertEqual(keys_of("end", ("ts_ms",)), set(self.table("`end`, one per")))
        self.assertEqual(keys_of("stats", ("ts_ms",)), set(self.table("`stats`:")))
        meta = rows[0]
        said = set(self.table("`meta`:"))
        self.assertEqual(
            said,
            {f"capture.{key}" for key in meta["capture"]}
            | {"policies.<pool>.name", "hash"}
            | {
                f"policies.<pool>.params.{key}"
                for policy in meta["policies"].values()
                for key in policy["params"]
            },
        )
        self.assertEqual(keys_of("meta", ("ts_ms",)), {k.split(".")[0] for k in said})

    def test_the_readers_take_the_example_as_the_tables_say(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "router").mkdir()
            (run / "router/decisions-0-0000.ndjson").write_text(
                "".join(json.dumps(row) + "\n" for row in self.example())
            )
            found = records.read(run)
        u0, u1 = "http://p:1@0", "http://p:1@1"
        requests = [{"request_id": "r1"}, {"request_id": "r2"}, {"request_id": "r3"}]
        self.assertEqual(
            records.placement(found, requests, "prefill"), {"r1": u0, "r2": u1}
        )
        self.assertEqual(
            records.placement(found, requests, "decode"), {"r1": "http://d:1"}
        )
        self.assertEqual(
            (found.sample, found.max_candidates, found.dropped, found.stopped),
            (1.0, 2, 0, {"shutdown"}),
        )
        self.assertFalse(found.cut_off)
        self.assertEqual(found.policies["prefill"]["name"], "agentic")
        self.assertEqual(
            found.policies["prefill"]["params"]["request_token_equivalent"], 256
        )
        # r2 continues r1: its first three blocks, then two of its own; r2's
        # row has no `hash`, so the file's holds, and its blocks are of 16 tokens.
        first, second = found.chains.chain("r1"), found.chains.chain("r2")
        self.assertEqual(list(second[:3]), list(first[:3]))
        self.assertEqual((len(first), len(second)), (4, 5))
        self.assertEqual(first[0], 2**63 + 1)  # the 64 bits are kept
        self.assertEqual((found.chains.scheme, found.chains.block), ("router", 16))
        leg, other = found.legs["r1"]["prefill"], found.legs["r2"]["prefill"]
        self.assertTrue(records.cut(leg))  # 2 of candidates_total 8
        self.assertFalse(records.cut(other))
        self.assertEqual(records.reusable(leg["candidates"][0]), 48)
        self.assertEqual((records.prompt_of(leg), records.prompt_of(other)), (64, 80))
        self.assertEqual(
            (shadow.outcome(leg), shadow.outcome(other)), ("other_target", "no_pick")
        )
        self.assertEqual(shadow.picks(found, requests, "prefill"), {"r1": u1})
        self.assertEqual(
            records.branches(found, requests, "prefill"),
            {("agentic", "hit"): 1.0, ("agentic", "relocate"): 1.0},
        )
        end = found.ends["r1"]
        self.assertEqual(end["t_first_byte_ms"] - end["t_dispatch_ms"], 400.0)
        self.assertNotIn("r2", found.ends)


class RecordsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def assertNumber(self, node: dict, value: float, n: int | None = None):
        self.assertAlmostEqual(node["value"], value, places=9, msg=node["source"])
        if n is not None:
            self.assertEqual(node["n"], n, node["source"])

    def card(self, name="run_tiny_agentic", **how) -> dict:
        run = make_run(self.root, name)
        write_decisions(run, **how)
        return scorecard.analyze(run)

    def test_the_rows_of_the_last_attempt_and_the_chains(self):
        run = make_run(self.root)
        path = write_decisions(run)
        with gzip.open(str(path) + ".gz", "wt") as packed:
            packed.write(path.read_text())
        path.unlink()
        read = records.read(run)
        self.assertEqual((read.dropped, read.cut_off), (0, []))
        self.assertEqual(
            read.policies["prefill"]["params"], {"request_token_equivalent": 10}
        )
        self.assertEqual(read.attempt["r3"], 1)
        self.assertEqual(read.legs["r3"]["prefill"]["dispatched"], U1)
        self.assertEqual(read.ends["r3"]["status"], 200)
        self.assertEqual(sorted(read.legs["r1"]), ["decode", "prefill"])
        self.assertNotIn("blocks", read.legs["r1"]["prefill"])
        for request, _, _, _, chain, unit in REQUESTS:
            self.assertEqual(
                list(read.chains.chain(request)), [2**63 + block for block in chain]
            )
            self.assertEqual(
                records.placement(read, [{"request_id": request}], "prefill"),
                {request: unit},
            )
        self.assertEqual((read.chains.scheme, read.chains.block), ("router", 10))
        # The token count each chain was hashed from, for the last block's rule.
        self.assertEqual(read.chains.tokens, {r[0]: 10 * len(r[4]) for r in REQUESTS})
        # The unit a request went to is the dispatched one, whatever the policy chose.
        read.legs["r1"]["prefill"]["chosen"] = "http://elsewhere:1"
        self.assertEqual(
            records.placement(read, [{"request_id": "r1"}], "prefill"), {"r1": U0}
        )
        self.assertIsNone(records.read(make_run(self.root, "none")))

    def test_the_placement_is_exact_and_the_chains_are_the_records(self):
        card = self.card()
        self.assertTrue(card["validity"]["ok"], card["validity"]["reasons"])
        self.assertNumber(card["window"]["joined"], 1.0, 5)
        self.assertIn(
            "router/decisions-*.ndjson, by request id",
            card["window"]["joined"]["source"],
        )
        cache = card["cache"]
        self.assertNumber(cache["L3"], 80 / PROMPT, 5)
        self.assertIn("(decision records)", cache["L3"]["source"])
        self.assertNotIn("approximate", cache["L3"]["source"])
        self.assertIn(
            "the decision records' chains (router blocks of 10 tokens)",
            cache["L0"]["source"],
        )
        self.assertNumber(cache["L0"], 160 / PROMPT, 5)
        self.assertNumber(cache["L1"], 130 / PROMPT, 5)
        self.assertNumber(cache["rr"], 70 / PROMPT, 5)
        self.assertNumber(cache["model_gap"], 0.0)
        # Records with the chains of fewer requests than bench/ has: the chains of bench/ serve.
        run = make_run(self.root, "sampled")
        path = write_decisions(run)
        lines = path.read_text().splitlines(True)
        path.write_text(
            "".join(
                line for line in lines if '"r5"' not in line or '"blocks"' not in line
            )
        )
        sampled = scorecard.analyze(run)
        self.assertIn(
            "bench/chains.jsonl (test blocks", sampled["cache"]["L0"]["source"]
        )
        self.assertNumber(sampled["cache"]["L0"], 160 / PROMPT, 5)
        # Records without block hashes: the chains of bench/ serve.
        bare = self.card("bare", blocks=False)
        self.assertNumber(bare["cache"]["L3"], 80 / PROMPT, 5)
        self.assertIn("bench/chains.jsonl (test blocks", bare["cache"]["L0"]["source"])

    def rewritten(self, name: str, change, chains: bool = True, **how) -> Path:
        """The tiny run with its decision rows passed through `change`."""
        run = make_run(self.root, name, chains=chains)
        path = write_decisions(run, **how)
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        path.write_text("".join(json.dumps(row) + "\n" for row in change(rows)))
        return run

    def test_the_first_row_of_a_request_has_its_chain_in_either_form(self):
        old = self.card("old")
        run = make_run(self.root, "new")
        text = write_decisions(run, form="new").read_text()
        # One row per request has blocks: r3's is its first attempt's.
        self.assertEqual(text.count('"blocks"'), 6)
        self.assertEqual(text.count('"hash"'), 7)
        new = scorecard.analyze(run)
        for part in ("window", "cache", "info", "decision", "validity", "verdict"):
            self.assertEqual(new[part], old[part], part)

        # An old router wrote the chain on every row of a request: here w1's
        # decode row comes after r1's first row and continues r1, which
        # continues w1. The first of a request's rows holds.
        def late(rows):
            leg = next(
                r
                for r in rows
                if r.get("request_id") == "w1" and r.get("pool") == "decode"
            )
            rows.remove(leg)
            leg["blocks"] = {"after": "r1", "keep": 4, "append": []}
            at = next(i for i, r in enumerate(rows) if r.get("request_id") == "r1")
            return rows[: at + 1] + [leg] + rows[at + 1 :]

        run = self.rewritten("late", late)
        read = records.read(run)
        self.assertEqual(
            list(read.chains.chain("w1")), [2**63 + b for b in (1, 2, 3, 4)]
        )
        self.assertEqual(scorecard.analyze(run)["cache"], old["cache"])
        looped = rundir.Chains()
        looped.add("a", {"after": "b", "keep": 1, "append": [1]})
        looped.add("b", {"after": "a", "keep": 1, "append": [2]})
        with self.assertRaisesRegex(rundir.RunError, "chain of a continues itself"):
            looped.chain("a")

    def test_requests_hashed_another_way_than_most_are_set_aside(self):
        def early(rows):
            for row in rows:
                if row.get("request_id") == "w1" and "hash" in row:
                    row["hash"] = {"scheme": "router", "block": 16}
            return rows

        # With bench/chains.jsonl beside the records its chains serve, as they have w1's.
        whole = scorecard.analyze(self.rewritten("whole", early))
        self.assertIn("bench/chains.jsonl", whole["cache"]["L0"]["source"])
        self.assertNumber(whole["cache"]["L0"], 160 / PROMPT, 5)
        run = self.rewritten("early", early, chains=False)
        read = records.read(run)
        self.assertEqual(read.chains.foreign, {"w1"})
        self.assertNotIn("w1", read.chains)
        self.assertIn("r1", read.chains)
        self.assertEqual((read.chains.scheme, read.chains.block), ("router", 10))
        card = scorecard.analyze(run)
        self.assertIn(
            "cache: 1 requests are hashed another way than most (router blocks of "
            "10 tokens): they are not replayed",
            card["validity"]["reasons"],
        )
        # Without w1 in the caches r1 reuses nothing: 160 - 40 tokens.
        self.assertNumber(card["cache"]["L0"], 120 / PROMPT, 5)
        self.assertTrue(card["validity"]["ok"], card["validity"]["reasons"])
        self.assertFalse(
            [r for r in self.card("same")["validity"]["reasons"] if "hashed" in r]
        )

        # The last request of the file hashed another way: most are still the 10-token ones.
        def last(rows):
            for row in rows:
                if row.get("request_id") == "r5" and "hash" in row:
                    row["hash"] = {"scheme": "engine", "block": 10}
            return rows

        run = self.rewritten("last", last, chains=False)
        read = records.read(run)
        self.assertEqual(read.chains.foreign, {"r5"})
        self.assertEqual((read.chains.scheme, read.chains.block), ("router", 10))
        self.assertIn(
            "check: 1 of 5 requests in the window have no block chain",
            scorecard.analyze(run)["validity"]["reasons"],
        )

    def test_the_routers_estimate_of_a_prompt_serves_where_it_has_no_tokens(self):
        counted = self.card("counted")
        run = make_run(self.root, "estimated")
        write_decisions(run, form="new", estimated=("r2", "r3"))
        card = scorecard.analyze(run)
        note = "; 2 of the decisions count the prompt by the router's text estimate"
        for part, keys in (
            ("info", ("miss_by_reason",)),
            ("decision", ("regret_p50_ms", "regret_p90_ms", "sensitivity")),
        ):
            for key in keys:
                self.assertEqual(
                    json.loads(json.dumps(card[part][key]).replace(note, "")),
                    counted[part][key],
                    key,
                )
        self.assertTrue(
            card["info"]["miss_by_reason"]["uncached"]["source"].endswith(note)
        )
        self.assertTrue(card["decision"]["regret_p50_ms"]["source"].endswith(note))
        self.assertNotIn("text estimate", json.dumps(counted))

    def test_a_capture_that_stopped_says_so(self):
        def cut(sample, stopped):
            def change(rows):
                rows[0]["capture"]["sample"] = sample
                rows[-1]["stopped"] = stopped
                return [r for r in rows if r.get("request_id") not in ("r4", "r5")]

            return change

        covers = (
            "check: router/decisions-*.ndjson covers 60.0% of the window's requests"
        )
        for name, sample, stopped, why in (
            ("timed", 1.0, "max_seconds", ": the capture stopped at max_seconds"),
            ("sized", 1.0, "max_bytes", ": the capture stopped at max_bytes"),
            ("whole", 1.0, "shutdown", ""),
        ):
            card = scorecard.analyze(self.rewritten(name, cut(sample, stopped)))
            self.assertIn(covers + why, card["validity"]["reasons"], name)
            self.assertFalse(card["validity"]["ok"])

    def test_a_capture_of_a_part_of_the_sessions_keeps_its_decisions_numbers(self):
        def sampled(rows):
            rows[0]["capture"]["sample"] = 0.5
            return [r for r in rows if r.get("request_id") not in ("r4", "r5")]

        card = scorecard.analyze(self.rewritten("part", sampled))
        reasons = card["validity"]["reasons"]
        # No check fails: L3 alone needs every request's unit.
        self.assertTrue(card["validity"]["ok"], reasons)
        self.assertNotIn("L3", card["cache"])
        self.assertIn(
            "cache.L3: the capture sampled 0.5 of the sessions: L3 needs the unit of every request",
            reasons,
        )
        self.assertIn(
            "info, decision: the capture sampled 0.5 of the sessions: the numbers from the "
            "decision rows are of the 3 recorded requests of the window",
            reasons,
        )
        self.assertNumber(card["window"]["joined"], 0.6, 5)
        # r1 and r3 of the three recorded requests have an estimate and an engine count.
        self.assertNumber(card["info"]["comparable_coverage"], 2 / 3, 3)
        self.assertNotIn("no_record", card["info"]["not_comparable"])
        self.assertEqual(card["decision"]["regret_p50_ms"]["n"], 3)
        # The other requests' chains are in bench/: the levels are of all requests.
        self.assertNumber(card["cache"]["L0"], 160 / PROMPT, 5)
        # Without them the levels are of the recorded sessions, and say so.
        alone = scorecard.analyze(self.rewritten("alone", sampled, chains=False))
        self.assertTrue(alone["validity"]["ok"], alone["validity"]["reasons"])
        self.assertIn(
            "cache: the capture sampled 0.5 of the sessions: the levels are replayed on the 3 "
            "of the window's 5 requests it recorded, and what they and the other requests "
            "reuse of each other is not seen",
            alone["validity"]["reasons"],
        )
        self.assertEqual(alone["cache"]["L0"]["n"], 3)
        # A request of a session that was not sampled has no row: it is not one
        # the router recorded without its chain.
        self.assertNumber(alone["window"]["untokenized"], 0.0, 0)
        # One that it did record so is counted, and L3 keeps its first reason.
        both = scorecard.analyze(
            self.rewritten("both", sampled, chains=False, untokenized=("r1",))
        )
        self.assertNumber(both["window"]["untokenized"], 0.2, 1)
        self.assertEqual(
            [r for r in both["validity"]["reasons"] if r.startswith("cache.L3:")],
            [
                (
                    "cache.L3: the capture sampled 0.5 of the sessions: L3 needs the unit of "
                    "every request"
                )
            ],
        )
        self.assertEqual(both["cache"]["L0"]["n"], 2)

    def test_without_router_scrapes_the_branches_come_from_the_rows(self):
        run = make_run(self.root, "quiet", router=False)
        write_decisions(run)
        decision = scorecard.analyze(run)["decision"]
        self.assertEqual(decision["policy"], "agentic")
        # Of the window's five: r3's last attempt is a hit, its first was a relocate.
        self.assertEqual(
            {
                k: (round(v["value"], 9), v["n"])
                for k, v in decision["branches"].items()
            },
            {"hit": (0.6, 3), "relocate": (0.2, 1), "miss": (0.2, 1)},
        )
        self.assertEqual(
            decision["branches"]["hit"]["source"],
            "branch of the decision rows of the window's requests, prefill leg",
        )
        scraped = self.card("scraped")["decision"]["branches"]
        self.assertIn("mesh_route_branch_total", scraped["hit"]["source"])

    def test_the_time_to_first_token_by_the_branch_that_placed_the_request(self):
        run = make_run(self.root, "timed")
        write_decisions(run)
        # r1, r3 and r5 were hits (r3 on its second attempt), r2 a relocate, r4 a miss.
        slow = {"r1": 100.0, "r3": 300.0, "r5": 900.0, "r2": 2000.0, "r4": 50.0}
        path = run / "bench/requests.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            row["ttft_ms"] = slow.get(row["request_id"], row["ttft_ms"])
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        by_branch = scorecard.analyze(run, ladder=False)["decision"]["ttft_by_branch"]
        self.assertEqual(list(by_branch), ["hit", "relocate", "miss"])
        got = {
            f"{branch}.{name}": (round(node["value"], 9), node["n"])
            for branch, numbers in by_branch.items()
            for name, node in numbers.items()
        }
        self.assertEqual(
            got,
            {
                "hit.mean_s": (round(1.3 / 3, 9), 3),
                "hit.p50_s": (0.3, 3),
                "hit.p90_s": (0.9, 3),
                "relocate.mean_s": (2.0, 1),
                "relocate.p50_s": (2.0, 1),
                "relocate.p90_s": (2.0, 1),
                "miss.mean_s": (0.05, 1),
                "miss.p50_s": (0.05, 1),
                "miss.p90_s": (0.05, 1),
            },
        )
        bare = scorecard.analyze(make_run(self.root, "bare"), ladder=False)
        self.assertNotIn("ttft_by_branch", bare["decision"])
        self.assertIn(
            "decision.ttft_by_branch: needs decision records",
            bare["validity"]["reasons"],
        )

    def test_rows_of_a_policy_that_weighs_no_reuse_and_counts_no_prompt(self):
        """As `round_robin` and `dp_sticky` write them: candidates with their
        load alone, no prompt count; and no router histogram of the wait."""

        def plain(rows):
            for row in rows:
                if row.get("row") == "decision":
                    row.pop("prompt_tokens", None)
                    row.pop("est_cached_tokens", None)
                    row["policy"] = "round_robin"
                    row["candidates"] = [
                        {
                            k: v
                            for k, v in c.items()
                            if k in ("unit", "healthy", "active", "inflight_prefill")
                        }
                        for c in row["candidates"]
                    ]
            return rows

        card = scorecard.analyze(self.rewritten("plain", plain))
        reasons = card["validity"]["reasons"]
        self.assertIn(
            "info.miss_by_reason: the candidates of round_robin's decision rows have no reusable "
            "tokens by tier (the policy weighs none): the miss cannot be split by where the blocks were",
            reasons,
        )
        self.assertFalse([r for r in reasons if "no decision row with candidates" in r])
        self.assertNotIn("miss_by_reason", card["info"])
        # 6 requests, a prefill and a decode row each, and r3's first attempt.
        self.assertIn(
            "info, decision: 12 decision rows carry no prompt token count: the client's count "
            "of the request stands in, in the numbers taken from the rows",
            reasons,
        )
        self.assertTrue(
            card["decision"]["regret_p50_ms"]["source"].endswith(
                "; 5 of the decisions have no prompt count and take the client's"
            )
        )
        self.assertNumber(
            card["cache"]["L3"], 80 / PROMPT, 5
        )  # the chains need no count
        # The wait before dispatch, 10 ms in every end row, of a time to first token of 0.5 s.
        wait = card["overhead"]["dispatch_wait_ms"]
        self.assertNumber(wait, 10.0, 5)
        self.assertEqual(
            wait["source"], "mean t_dispatch_ms of the decision records' end rows"
        )
        self.assertNumber(card["overhead"]["dispatch_wait_share"], 0.02, 5)
        self.assertFalse([r for r in reasons if "dispatch_wait" in r])

    def test_coverage_and_the_miss_by_reason(self):
        info = self.card()["info"]
        self.assertNumber(info["comparable_coverage"], 3 / 5, 5)
        self.assertEqual(
            list(info["not_comparable"]), ["no_estimate", "no_engine_count"]
        )
        self.assertNumber(info["not_comparable"]["no_estimate"], 1 / 5, 1)
        self.assertNumber(info["not_comparable"]["no_engine_count"], 1 / 5, 1)
        expected = {
            "elsewhere_device": 20,
            "lower_tier": 30,
            "peer_lower_tier": 0,
            "filtered": 10,
            "uncached": 80,
            "unknown": 0,
        }
        self.assertEqual(sorted(info["miss_by_reason"]), sorted(expected))
        for reason, tokens in expected.items():
            self.assertNumber(info["miss_by_reason"][reason], tokens / PROMPT, 5)

    def test_regret_and_the_cost_models_error(self):
        decision = self.card()["decision"]
        # 40 tokens computed per request in 0.1 s: 400 tokens a second.
        self.assertNumber(decision["prefill_tokens_per_s"], 400.0, 5)
        self.assertNumber(decision["regret_p50_ms"], 0.0, 5)
        # r2 went to u1 with 20 tokens in flight and 40 to compute; u0 had 20 to compute.
        # r3's better candidate was not healthy, so it is no regret.
        self.assertNumber(decision["regret_p90_ms"], 100.0, 5)
        self.assertNumber(decision["cost_model_error"], 0.5, 5)

    def test_sensitivity_of_the_agentic_cost(self):
        sensitivity = self.card()["decision"]["sensitivity"]
        self.assertNumber(sensitivity["reproduced"], 1.0, 4)
        flips = {
            key: node["value"]
            for key, node in sensitivity.items()
            if key != "reproduced"
        }
        self.assertEqual(
            flips,
            {
                "inflight_dropped": 0.0,
                "inflight_doubled": 0.25,
                "miss_dropped": 0.0,
                "miss_doubled": 0.25,
                "active_dropped": 0.25,
                "active_doubled": 0.0,
            },
        )
        run = make_run(self.root, "sticky")
        path = write_decisions(run)
        path.write_text(
            path.read_text().replace('"name": "agentic"', '"name": "dp_sticky"')
        )
        card = scorecard.analyze(run)
        self.assertNotIn("sensitivity", card["decision"])
        self.assertIn(
            "decision.sensitivity: no cost formula for policy dp_sticky",
            card["validity"]["reasons"],
        )

    def test_a_candidate_without_unit_matches_no_unit(self):
        """The README's table of `candidates`: a candidate without `unit` is
        not the chosen or the dispatched unit of a row, also not of a row
        that names none. The figures below are worked out from DECISIONS,
        at the engines' 400 tokens a second."""

        def leg(rows, request):
            """The prefill row of the request's last attempt."""
            return [
                row
                for row in rows
                if row.get("row") == "decision"
                and row.get("pool") == "prefill"
                and row["request_id"] == request
            ][-1]

        def nameless(rows):
            del leg(rows, "r5")["candidates"][0]["unit"]  # u0, where r5 went
            return rows

        # r5's row has no candidate of its unit: it gives no regret, no miss
        # by reason and no sensitivity. Of r1 to r4: only r2 has a regret
        # (100 ms), and the estimates are off by 50%, 0, 50% and 0.
        card = scorecard.analyze(self.rewritten("nameless", nameless))
        decision = card["decision"]
        self.assertNumber(decision["regret_p50_ms"], 0.0, 4)
        self.assertNumber(decision["regret_p90_ms"], 100.0, 4)
        self.assertNumber(decision["cost_model_error"], 0.25, 4)
        # Without r5's 70 prompt tokens, 10 of them uncached: 210 and 70.
        self.assertEqual(
            {
                reason: (round(node["value"] * 210, 6), node["n"])
                for reason, node in card["info"]["miss_by_reason"].items()
            },
            {
                "elsewhere_device": (20, 4),
                "lower_tier": (30, 4),
                "peer_lower_tier": (0, 4),
                "filtered": (10, 4),
                "uncached": (70, 4),
                "unknown": (0, 4),
            },
        )
        # r1, r2 and r4 are left with two healthy candidates and their chosen
        # one among them; r2 alone flips, under three of the six changes.
        sensitivity = decision["sensitivity"]
        self.assertNumber(sensitivity["reproduced"], 1.0, 3)
        self.assertEqual(
            {k: v["value"] for k, v in sensitivity.items() if k != "reproduced"},
            {
                "inflight_dropped": 0.0,
                "inflight_doubled": 1 / 3,
                "miss_dropped": 0.0,
                "miss_doubled": 1 / 3,
                "active_dropped": 1 / 3,
                "active_doubled": 0.0,
            },
        )

        def unchosen(rows):
            del leg(rows, "r2")["chosen"]
            del leg(rows, "r2")["candidates"][0]["unit"]
            return rows

        # A row that names no chosen unit has no chosen candidate: the one
        # without `unit` is not it. r2 gives no regret (the others have
        # none) and no sensitivity (of r1, r4 and r5 nothing flips).
        card = scorecard.analyze(self.rewritten("unchosen", unchosen))
        decision = card["decision"]
        self.assertNumber(decision["regret_p50_ms"], 0.0, 4)
        self.assertNumber(decision["regret_p90_ms"], 0.0, 4)
        self.assertNumber(decision["cost_model_error"], 0.5, 4)
        self.assertNumber(decision["sensitivity"]["reproduced"], 1.0, 3)
        self.assertEqual(
            {k: v["value"] for k, v in decision["sensitivity"].items()},
            {"reproduced": 1.0}
            | {
                f"{term}_{how}": 0.0
                for term in ("inflight", "miss", "active")
                for how in ("dropped", "doubled")
            },
        )
        # Its dispatched unit is named and has a candidate: the miss is whole.
        self.assertNumber(
            card["info"]["miss_by_reason"]["elsewhere_device"], 20 / 280, 5
        )

        def unsent(rows):
            del leg(rows, "r2")["dispatched"]
            del leg(rows, "r2")["candidates"][0]["unit"]
            return rows

        # Nor is it the dispatched unit of a row that names none: r2's 40
        # prompt tokens, 20 on another unit's device and 20 uncached, are out.
        card = scorecard.analyze(self.rewritten("unsent", unsent))
        self.assertEqual(
            {
                reason: (round(node["value"] * 240, 6), node["n"])
                for reason, node in card["info"]["miss_by_reason"].items()
            },
            {
                "elsewhere_device": (0, 4),
                "lower_tier": (30, 4),
                "peer_lower_tier": (0, 4),
                "filtered": (10, 4),
                "uncached": (60, 4),
                "unknown": (0, 4),
            },
        )
        # The chosen unit is named: against the nameless candidate, which
        # would have finished 100 ms sooner, r2 has its regret.
        self.assertNumber(card["decision"]["regret_p90_ms"], 100.0, 5)

    def test_a_row_without_a_branch_is_counted_under_unnamed(self):
        def card_of(name: str, change) -> dict:
            """Without scrapes of the router: the branches are the rows'."""
            run = make_run(self.root, name, router=False)
            path = write_decisions(run)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            for row in rows:
                if row.get("row") == "decision" and row.get("pool") == "prefill":
                    change(row)
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            return scorecard.analyze(run)

        def one(row):
            if row["request_id"] == "r2":
                del row["branch"]

        # r2 was the relocate: three hits, one row without a branch, one miss.
        decision = card_of("one", one)["decision"]
        self.assertEqual(decision["policy"], "agentic")
        self.assertEqual(
            {
                k: (round(v["value"], 9), v["n"])
                for k, v in decision["branches"].items()
            },
            {"hit": (0.6, 3), "unnamed": (0.2, 1), "miss": (0.2, 1)},
        )
        self.assertEqual(list(decision["ttft_by_branch"]), ["hit", "unnamed", "miss"])
        self.assertNumber(decision["ttft_by_branch"]["unnamed"]["mean_s"], 0.5, 1)

        def every(row):
            del row["branch"], row["policy"]

        # No row names a branch or a policy: one branch, and the policy is null.
        card = card_of("every", every)
        decision = card["decision"]
        self.assertIsNone(decision["policy"])
        self.assertEqual(list(decision["branches"]), ["unnamed"])
        self.assertNumber(decision["branches"]["unnamed"], 1.0, 5)
        self.assertEqual(list(decision["ttft_by_branch"]), ["unnamed"])
        for name in ("mean_s", "p50_s", "p90_s"):
            self.assertNumber(decision["ttft_by_branch"]["unnamed"][name], 0.5, 5)
        self.assertNotIn('"None"', json.dumps(card))

    def test_rows_that_list_a_part_of_their_candidates(self):
        whole = self.card("whole")
        self.assertEqual(
            [r for r in whole["validity"]["reasons"] if "a part of" in r], []
        )
        # For r1 and r3 the policy weighed 40 candidates and the rows list two.
        card = self.card("part", cut=("r1", "r3"))
        reasons = card["validity"]["reasons"]
        self.assertTrue(card["validity"]["ok"], reasons)
        self.assertIn(
            "info, decision: 2 decision rows list a part of the candidates their policy "
            "weighed, at most 2: the reasons of a miss, the regret and the shadow's load go by "
            "the listed ones, which hold the units they need; the sensitivity needs every "
            "candidate and leaves these rows out",
            reasons,
        )
        # What goes by the units a row always lists is computed, and says so.
        tail = "; 2 of the decisions list a part of their candidates, the ones this number needs among them"
        pairs = [
            (card["info"]["miss_by_reason"][r], whole["info"]["miss_by_reason"][r])
            for r in whole["info"]["miss_by_reason"]
        ]
        pairs += [
            (card["decision"][key], whole["decision"][key])
            for key in ("regret_p50_ms", "regret_p90_ms")
        ]
        self.assertEqual(len(pairs), 8)
        for mine, full in pairs:
            self.assertEqual((mine["value"], mine["n"]), (full["value"], full["n"]))
            self.assertEqual(mine["source"], full["source"] + tail)
        self.assertEqual(
            card["decision"]["cost_model_error"], whole["decision"]["cost_model_error"]
        )
        # What a decision would be under another weight is not: r1 is left out
        # with r3, and of r2, r4 and r5 one flips where one of four did.
        sensitivity = card["decision"]["sensitivity"]
        self.assertNumber(sensitivity["reproduced"], 1.0, 3)
        self.assertTrue(
            sensitivity["reproduced"]["source"].endswith(
                "the cost formula gives; 2 decisions that list a part of their candidates "
                "are left out"
            )
        )
        self.assertEqual(
            {k: v["value"] for k, v in sensitivity.items() if v["value"] not in (0, 1)},
            {"inflight_doubled": 1 / 3, "miss_doubled": 1 / 3, "active_dropped": 1 / 3},
        )
        left_out = (
            "decision.sensitivity: {} agentic decisions list a part of their candidates "
            "(candidates_total): what a decision would be under another weight needs every "
            "candidate, they are left out"
        )
        self.assertIn(left_out.format(2), reasons)
        # A cut row of the warm-up is none of the window's.
        warm = self.card("warm", cut=("w1",))
        self.assertEqual(
            [r for r in warm["validity"]["reasons"] if "a part of" in r], []
        )
        self.assertEqual(warm["decision"]["sensitivity"]["reproduced"]["n"], 4)
        # Every row cut: no sensitivity at all, and the reason is that one.
        card = self.card("cut", cut=tuple(request[0] for request in REQUESTS))
        self.assertNotIn("sensitivity", card["decision"])
        self.assertEqual(
            [r for r in card["validity"]["reasons"] if "sensitivity" in r][:1],
            [left_out.format(5)],
        )
        self.assertEqual(
            len(
                [r for r in card["validity"]["reasons"] if "decision.sensitivity" in r]
            ),
            1,
        )
        self.assertEqual(card["info"]["miss_by_reason"]["uncached"]["n"], 5)
        self.assertNumber(card["decision"]["regret_p90_ms"], 100.0, 5)

        # A third candidate no figure needs, listed, and then left out of the list.
        third = {"unit": "http://p:1@2", "healthy": True, "active": 9}
        third |= {"inflight_prefill": 500, "gpu": 0, "cost": 9000.0}

        def wide(rows):
            for row in rows:
                if row.get("pool") == "prefill":
                    row["candidates"].append(dict(third))
            return rows

        def narrow(rows):
            for row in rows:
                if row.get("pool") == "prefill":
                    row["candidates_total"] = 3
            rows[0]["capture"]["max_candidates"] = 2
            return rows

        full = scorecard.analyze(self.rewritten("wide", wide))
        part = scorecard.analyze(self.rewritten("narrow", narrow))
        for section, keys in (
            ("info", ("miss_by_reason", "comparable_coverage")),
            ("decision", ("regret_p50_ms", "regret_p90_ms", "cost_model_error")),
        ):
            for key in keys:
                self.assertEqual(
                    json.dumps(part[section][key]).replace(
                        tail.replace("2 of", "5 of"), ""
                    ),
                    json.dumps(full[section][key]),
                    key,
                )
        self.assertEqual(full["decision"]["sensitivity"]["reproduced"]["n"], 5)
        self.assertNotIn("sensitivity", part["decision"])

        # A row that says how many its policy weighed and lists them all is whole.
        def counted(rows):
            for row in rows:
                if row.get("pool") == "prefill":
                    row["candidates_total"] = 2
            return rows

        self.assertEqual(scorecard.analyze(self.rewritten("counted", counted)), whole)

    def test_requests_recorded_without_their_chain(self):
        run = make_run(self.root, "bare", chains=False)
        write_decisions(run, untokenized=("r4",))
        card = scorecard.analyze(run)
        reasons = card["validity"]["reasons"]
        # The capture never waits for a request's tokens: no check fails.
        self.assertTrue(card["validity"]["ok"], reasons)
        self.assertNumber(card["window"]["untokenized"], 0.2, 1)
        self.assertEqual(
            card["window"]["untokenized"]["source"],
            "requests of the window with a decision row and no block chain: the router did "
            "not have their tokens in time for the record",
        )
        self.assertNumber(card["window"]["joined"], 1.0, 5)
        without = "1 of the window's 5 requests were recorded without their chain"
        self.assertIn(
            f"cache: {without} (the router did not have their tokens in time): the levels "
            "are replayed on the others, and what they and those requests reuse of each "
            "other is not seen",
            reasons,
        )
        self.assertEqual([r for r in reasons if r.startswith("check:")], [])
        # r4's 60 prompt tokens are in no level: 40 + 20 + 40 + 60 of 220.
        self.assertNumber(card["cache"]["L0"], 160 / 220, 4)
        self.assertEqual(card["cache"]["L2"]["n"], 4)
        # The caches of the units need every request's blocks.
        self.assertNotIn("L3", card["cache"])
        self.assertIn(
            f"cache.L3: {without}: L3 needs the chain of every request", reasons
        )
        # What the rows say of the decisions needs no chain.
        self.assertEqual(card["decision"]["regret_p50_ms"]["n"], 5)
        # The engines' count of all five above the bound of four: the lookups'
        # times are not blamed for what the fifth request reused.
        self.assertFalse([r for r in reasons if "this bound" in r])
        path = run / "metrics/prefill-0.prom.gz"
        with gzip.open(path, "rt") as handle:
            text = handle.read()
        self.assertEqual(text.count("cached_tokens_total 4070\n"), 1)
        with gzip.open(path, "wt") as handle:
            handle.write(
                text.replace("cached_tokens_total 4070\n", "cached_tokens_total 4200\n")
            )
        self.assertIn(
            "cache.L0: the engines report more reuse (75.00%) than this bound (72.73%), which "
            "is of 80.0% of the window's requests (1 recorded without a chain): the engines' "
            "count is of all of them, and the others may reuse more of their prompts than these",
            scorecard.analyze(run)["validity"]["reasons"],
        )
        with gzip.open(path, "wt") as handle:
            handle.write(text)
        self.assertIn(
            "  requests 5   joined 100.0%   recorded without their chain 20.0%\n",
            scorecard.render(card, "bare"),
        )
        # Within what a join may lack, L3 is replayed with the other levels.
        with mock.patch.object(scorecard, "MIN_JOINED", 0.7):
            card = scorecard.analyze(run)
        self.assertEqual(card["cache"]["L3"]["n"], 4)
        self.assertNumber(card["window"]["untokenized"], 0.2, 1)
        self.assertEqual(
            [r for r in card["validity"]["reasons"] if "without their chain" in r],
            [r for r in reasons if r.startswith(f"cache: {without}")],
        )
        # The warm-up's request is none of the window's.
        run = make_run(self.root, "warm", chains=False)
        write_decisions(run, untokenized=("w1",))
        card = scorecard.analyze(run)
        self.assertNumber(card["window"]["untokenized"], 0.0, 0)
        self.assertEqual(
            [r for r in card["validity"]["reasons"] if "without their chain" in r], []
        )
        # Every recorded request has its chain: counted as none, and not in the text.
        card = scorecard.analyze(self.rewritten("all", lambda rows: rows, chains=False))
        self.assertNumber(card["window"]["untokenized"], 0.0, 0)
        self.assertNotIn("without their chain", scorecard.render(card, "all"))
        self.assertEqual(card["cache"]["L3"]["n"], 5)
        # Where bench/chains.jsonl has the chains of all requests, they are replayed.
        run = make_run(self.root, "bench")
        write_decisions(run, untokenized=("r4",))
        card = scorecard.analyze(run)
        self.assertNotIn("untokenized", card["window"])
        self.assertNumber(card["cache"]["L0"], 160 / PROMPT, 5)
        self.assertEqual(card["cache"]["L3"]["n"], 5)

    def test_no_cache_side_verdict_from_levels_of_a_part_of_the_requests(self):
        def sampled(rows):
            rows[0]["capture"]["sample"] = 0.5
            return [r for r in rows if r.get("request_id") not in ("r4", "r5")]

        def half(rows):
            rows[0]["capture"]["sample"] = 0.5
            return rows

        def withheld(share: str, why: str) -> str:
            """The verdict as a pattern: the cache side word for word, then the
            two load numbers, whose wording is held by the tests of the load
            side."""
            cache = (
                f"no verdict on the cache side: the levels are replayed on {share} of the "
                f"window's requests ({why}), and the engines' count of the reuse is of all "
                "of them, so the two do not compare; "
            )
            return f"^{re.escape(cache)}misplaced wait [^,;]+, imbalance P90 2\\.00$"

        capture = "the capture sampled 0.5 of the sessions"
        for name, change, how, share, count, why in (
            # The two ways to levels of a part: sessions the capture did not
            # sample, and requests it recorded without their chain.
            ("alone", sampled, {}, 0.6, 3, capture),
            (
                "bare",
                list,
                {"untokenized": ("r4",)},
                0.8,
                4,
                "1 recorded without a chain",
            ),
            (
                "both",
                sampled,
                {"untokenized": ("r1",)},
                0.4,
                2,
                f"{capture}; 1 recorded without a chain",
            ),
            # A capture that sampled and missed none of the window's sessions.
            (
                "lucky",
                half,
                {"untokenized": ("r4",)},
                0.8,
                4,
                "1 recorded without a chain",
            ),
        ):
            run = self.rewritten(name, change, chains=False, **how)
            card = scorecard.analyze(run)
            self.assertTrue(card["validity"]["ok"], card["validity"]["reasons"])
            covered = card["cache"]["covered"]
            self.assertNumber(covered, share, count)
            self.assertEqual(
                (covered["source"], covered["why"]),
                (
                    (
                        "requests of the window the levels were replayed on, of all its "
                        f"requests: {why}"
                    ),
                    why,
                ),
            )
            self.assertRegex(card["verdict"], withheld(f"{share:.1%}", why), name)
            self.assertIn(f"VERDICT  {card['verdict']}\n", scorecard.render(card, name))
        # Levels of every request of the window give the verdict they gave.
        for name, change, chains in (("whole", list, False), ("bench", sampled, True)):
            card = scorecard.analyze(self.rewritten(name, change, chains=chains))
            self.assertNotIn("covered", card["cache"])
            self.assertTrue(card["verdict"].startswith("capacity is short"), name)
        # So do levels that lack no more requests than a join may.
        run = self.rewritten("near", list, chains=False, untokenized=("r4",))
        with mock.patch.object(scorecard, "MIN_JOINED", 0.7):
            card = scorecard.analyze(run)
        self.assertNotIn("covered", card["cache"])
        self.assertTrue(card["verdict"].startswith("fix the replay model first"))
        # What comes before the cache side still does: a check that failed, and
        # a time to first token that routing does not control.
        run = self.rewritten("dropped", sampled, chains=False, dropped=2)
        card = scorecard.analyze(run)
        self.assertNumber(card["cache"]["covered"], 0.6, 3)
        self.assertEqual(
            card["verdict"],
            "data insufficient for a verdict: the recorder dropped 2 rows",
        )
        run = self.rewritten("slow", sampled, chains=False)
        path = run / "bench/requests.jsonl"
        path.write_text(
            path.read_text().replace('"ttft_ms": 500.0', '"ttft_ms": 2400.0')
        )
        card = scorecard.analyze(run)
        self.assertNumber(card["cache"]["covered"], 0.6, 3)
        self.assertTrue(
            card["verdict"].startswith("the system's bottleneck is not routing")
        )
        # Requests that are not replayed for another reason are said to be so.
        run = self.rewritten("countless", list, chains=False)
        path = run / "bench/requests.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        del rows[4]["prompt_tokens"]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        card = scorecard.analyze(run)
        self.assertNumber(card["cache"]["covered"], 0.8, 4)
        self.assertRegex(
            card["verdict"],
            withheld("80.0%", "the others have no chain or no prompt token count"),
        )

    def test_dropped_rows_and_a_file_cut_off_withhold_the_verdict(self):
        card = self.card("dropped", dropped=3)
        self.assertIn("check: the recorder dropped 3 rows", card["validity"]["reasons"])
        self.assertTrue(
            card["verdict"].startswith(
                "data insufficient for a verdict: the recorder dropped 3 rows"
            )
        )
        run = make_run(self.root, "cut")
        path = write_decisions(run, stats=False)
        path.write_text(
            path.read_text() + '{"v": 1, "row": "decision", "request_id": "x", "cand'
        )
        card = scorecard.analyze(run)
        self.assertIn(
            f"check: router/{path.name} has no last stats row: it was cut off",
            card["validity"]["reasons"],
        )
        self.assertFalse(card["validity"]["ok"])
        # A record that misses a request of the window: no L3.
        run = make_run(self.root, "holes")
        path = write_decisions(run)
        path.write_text(
            "".join(
                line for line in path.read_text().splitlines(True) if '"r4"' not in line
            )
        )
        card = scorecard.analyze(run)
        self.assertNumber(card["window"]["joined"], 4 / 5, 5)
        self.assertNotIn("L3", card["cache"])
        self.assertIn(
            "check: router/decisions-*.ndjson covers 80.0% of the window's requests",
            card["validity"]["reasons"],
        )
        self.assertNumber(card["info"]["not_comparable"]["no_record"], 1 / 5, 1)

    def test_the_text_has_the_coverage_and_the_regret(self):
        run = make_run(self.root)
        write_decisions(run)
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            self.assertEqual(cli.main(["analyze", str(run)]), 0)
        text = printed.getvalue()
        for line in (
            "        comparable coverage                                        60.0%",
            "        regret P50 / P90 (cost-model error 50%)                0 ms / 100 ms",
        ):
            self.assertIn(line, text)
        card = json.loads((run / "scorecard.json").read_text())
        self.assertNotIn(
            "decision.regret: needs decision records", card["validity"]["reasons"]
        )


def cut(path: Path) -> None:
    """Leaves the first half of the file's bytes, as a copy that was
    interrupted does."""
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])


def packed(path: Path, repeat: int = 1) -> Path:
    """The file as `<name>.gz`, its text `repeat` times over."""
    target = path.with_name(path.name + ".gz")
    target.write_bytes(gzip.compress(path.read_bytes() * repeat))
    path.unlink()
    return target


def damaged(path: Path) -> None:
    """A gzip file whose compressed data starts with a block of no known
    type: `zlib.error`, not the end of the file and not a wrong header."""
    data = gzip.compress(b"a line\n" * 100)
    path.write_bytes(data[:10] + b"\x07" + data[11:])


class UnreadableTest(unittest.TestCase):
    """A file of the run directory that cannot be read ends `doctor analyze`
    with exit status 2 and one line that names it; no card is written."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.count = 0

    def run_of(self, **how) -> Path:
        self.count += 1
        return make_run(self.root / str(self.count), **how)

    def refused(self, run: Path) -> str:
        """What `doctor analyze` says of the run, after `doctor analyze: `."""
        out, errors = run.parent / "card", io.StringIO()
        with (
            contextlib.redirect_stderr(errors),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            code = cli.main(["analyze", str(run), "--output", str(out)])
        lines = errors.getvalue().splitlines()
        self.assertEqual((code, len(lines)), (2, 1), errors.getvalue())
        self.assertTrue(lines[0].startswith("doctor analyze: "), lines[0])
        self.assertFalse(out.exists())
        return lines[0][len("doctor analyze: ") :]

    def assertRefused(self, run: Path, start: str) -> None:
        said = self.refused(run)
        self.assertTrue(said.startswith(start), said)

    def test_a_scrape_file_that_cannot_be_read(self):
        for name, harm, said in (
            ("ends early", cut, "cut (Compressed file ended before"),
            (
                "is not gzip",
                lambda path: path.write_text("# scrape_ts_ms 1\nup 1\n"),
                "cannot be read (Not a gzipped file",
            ),
            ("is damaged", damaged, "cannot be read ("),
        ):
            run = self.run_of()
            path = run / "metrics/prefill-0.prom.gz"
            harm(path)
            with self.subTest(name):
                self.assertRefused(run, f"{path}: {said}")
        # The reader itself raises the error the command prints.
        with self.assertRaisesRegex(rundir.RunError, r"prefill-0\.prom\.gz: cannot"):
            rundir.read_metrics(run, {}, 0, 1, ())

    def test_a_scrape_whose_stamp_is_no_time_or_whose_sample_is_no_number(self):
        for name, stamp in (
            ("no number", "# scrape_ts_ms soon"),
            ("no date", "# scraped_at yesterday"),
            ("no time zone", "# scraped_at 2026-11-30T00:53:40"),
            ("not finite", "# scraped_at nan"),
        ):
            run = self.run_of()
            path = run / "metrics/router.prom"
            path.write_text(path.read_text() + f"{stamp}\nmesh_x 1\n")
            with self.subTest(name):
                self.assertRefused(run, f"{path}: '{stamp}' is no time")
        # A scrape of the window with a sample that is no number, in a series
        # read scrape by scrape and in one read as its growth over the window.
        for series, scrapes in (
            ('atom:scheduler_requests{dp_rank="0",state="waiting"} 2', 1),
            (
                'atom:prefill_request_gpu_forward_seconds_sum{dp_rank="0",pp_rank="0"} 3.0',
                5,
            ),
        ):
            run = self.run_of()
            path = run / "metrics/prefill-0.prom.gz"
            with gzip.open(path, "rt") as handle:
                text = handle.read()
            self.assertEqual(text.count(series + "\n"), scrapes)
            name = series.rsplit(" ", 1)[0]
            with gzip.open(path, "wt") as handle:
                handle.write(text.replace(series + "\n", f"{name} many\n", 1))
            with self.subTest(series):
                self.assertEqual(
                    self.refused(run),
                    f"{path}: not Prometheus text (could not convert string to float: "
                    "'many')",
                )

    def test_decision_records_that_cannot_be_read(self):
        run = self.run_of()
        path = packed(write_decisions(run))
        cut(path)
        self.assertRefused(run, f"{path}: cut after line ")
        with self.assertRaisesRegex(rundir.RunError, r"\.ndjson\.gz: cut after line"):
            records.read(run)
        run = self.run_of()
        damaged(packed(write_decisions(run)))
        path = next((run / "router").glob("decisions-*"))
        self.assertRefused(run, f"{path}: cannot be read after line 0 (")
        # A line that is JSON and no object is not one a router that stopped
        # leaves: the 23rd line here, after the meta row, the three rows of
        # each of the six requests, the two of r3's first attempt and the
        # stats row.
        run = self.run_of()
        path = write_decisions(run)
        path.write_text(path.read_text() + "[1, 2]\n")
        self.assertEqual(self.refused(run), f"{path}:23: not a JSON object")
        # The line the router was writing when it stopped is still skipped,
        # and the card says the file was cut off.
        run = self.run_of()
        path = write_decisions(run, stats=False)
        path.write_text(path.read_text() + '{"v": 1, "row": "decision", "reque')
        self.assertIn(
            f"check: router/{path.name} has no last stats row: it was cut off",
            scorecard.analyze(run)["validity"]["reasons"],
        )

    def test_a_route_log_that_cannot_be_read(self):
        run = self.run_of()
        path = packed(run / "router/route.log", repeat=50)
        cut(path)
        self.assertRefused(run, f"{path}: cut after line ")
        # A line whose time is no time: the 13th, after the two lines of
        # each of the six requests.
        run = self.run_of()
        path = run / "router/route.log"
        path.write_text(
            path.read_text()
            + "2026-13-45 99:00:00  INFO mesh::route: Selected worker "
            + 'pool="prefill" worker="http://p:1" dp_rank=0\n'
        )
        self.assertEqual(
            self.refused(run), f"{path}:13: 2026-13-45 99:00:00 is no time"
        )

    def test_requests_and_chains_that_cannot_be_read(self):
        run = self.run_of()
        path = packed(run / "bench/requests.jsonl")
        path.write_bytes(b"not gzip at all\n")
        self.assertRefused(
            run, f"{path}: cannot be read after line 0 (Not a gzipped file"
        )
        run = self.run_of()
        path = run / "bench/chains.jsonl.gz"
        damaged(path)
        self.assertRefused(run, f"{path}: cannot be read after line 0 (")
        run = self.run_of()
        path = packed(run / "bench/requests.jsonl", repeat=50)
        cut(path)
        self.assertRefused(run, f"{path}: cut after line ")

    def test_a_time_of_config_md_that_is_no_number_of_seconds(self):
        run = self.run_of(bench_end_utc="inf")
        self.assertEqual(
            self.refused(run),
            f"{run / 'config.md'}: bench_end_utc is inf, not a number of seconds",
        )

    def test_a_fault_of_the_tool_is_neither_a_judgment_nor_an_input(self):
        """An error the tool did not foresee: its traceback, and a status
        that is not the 1 of a gate that failed or of an A/B without a
        conclusion, nor the 2 of an input that cannot be read."""
        run, errors = self.run_of(), io.StringIO()
        fault = mock.patch.object(scorecard, "analyze", side_effect=KeyError("oops"))
        with fault, contextlib.redirect_stderr(errors):
            code = cli.main(["analyze", str(run)])
        self.assertEqual(code, 3)
        self.assertIn("Traceback (most recent call last)", errors.getvalue())
        self.assertIn("KeyError: 'oops'", errors.getvalue())

    def test_a_failed_doctor_chains_leaves_the_chains_the_run_has(self):
        run = self.run_of()
        path = run / "bench/chains.jsonl.gz"
        before = path.read_bytes()
        # None in sys.modules makes `import pyarrow` fail, as where it is not installed.
        absent = mock.patch.dict(sys.modules, {"pyarrow": None})
        with absent, contextlib.redirect_stderr(io.StringIO()) as errors:
            code = cli.main(["chains", str(run), "--dataset", str(self.root)])
        self.assertEqual(code, 2)
        self.assertIn("doctor chains: reading the dataset needs", errors.getvalue())
        self.assertEqual(path.read_bytes(), before)

        def ends_early(rows, traces):
            yield {"hash": {"scheme": "agentx-trace"}}
            raise rundir.RunError("the dataset ends early")

        # A dataset that fails after the first row was written.
        traces = mock.patch.object(cli.importer, "agentx_traces", return_value={})
        chains = mock.patch.object(cli.importer, "agentx_chains", ends_early)
        with traces, chains, contextlib.redirect_stderr(io.StringIO()):
            code = cli.main(["chains", str(run), "--dataset", str(self.root)])
        self.assertEqual(code, 2)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(
            sorted(found.name for found in (run / "bench").iterdir()),
            ["chains.jsonl.gz", "requests.jsonl"],
        )
        # One that is read to its end takes the place of the chains.
        rows = [
            {"hash": {"scheme": "agentx-trace"}},
            {"request_id": "r1", "blocks": {"keep": 0, "append": [7, 8]}},
        ]
        chains = mock.patch.object(
            cli.importer, "agentx_chains", lambda *given: iter(rows)
        )
        with traces, chains, contextlib.redirect_stdout(io.StringIO()) as said:
            code = cli.main(["chains", str(run), "--dataset", str(self.root)])
        self.assertEqual(code, 0)
        self.assertEqual(said.getvalue(), "1 of 6 requests have a chain\n")
        with gzip.open(path, "rt") as handle:
            self.assertEqual([json.loads(line) for line in handle], rows)
        self.assertEqual(
            sorted(found.name for found in (run / "bench").iterdir()),
            ["chains.jsonl.gz", "requests.jsonl"],
        )


if __name__ == "__main__":
    unittest.main()
