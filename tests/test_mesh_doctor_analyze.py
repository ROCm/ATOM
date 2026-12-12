# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`doctor analyze` on a run directory small enough to work out by hand."""

import contextlib
import gzip
import io
import json
import re
import shutil
import statistics
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / ".github/scripts/atomesh/observability"
sys.path[:0] = [str(SCRIPTS), str(Path(__file__).resolve().parent)]

from doctor import cli, rundir, scorecard
from mesh_doctor_run import PROMPT, QUEUED, ROUTER_END, SCRAPE_AT, T0, U0, U1, make_run
from router_metrics_delta import parse


class AnalyzeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def card(self, **change) -> dict:
        return scorecard.analyze(make_run(self.root, **change))

    def assertNumber(self, node: dict, value: float, n: int | None = None):
        self.assertEqual(
            set(node) & {"value", "n", "source"}, {"value", "n", "source"}, node
        )
        self.assertAlmostEqual(node["value"], value, places=9, msg=node["source"])
        self.assertTrue(node["source"])
        if n is not None:
            self.assertEqual(node["n"], n, node["source"])

    def test_the_ladder_of_the_tiny_run(self):
        card = self.card()
        cache = card["cache"]
        self.assertNumber(cache["L0"], 160 / PROMPT, 5)
        self.assertNumber(cache["L1"], 130 / PROMPT, 5)
        self.assertNumber(cache["L2"], 130 / PROMPT, 5)
        self.assertNumber(cache["L3"], 80 / PROMPT, 5)
        self.assertNumber(cache["rr"], 70 / PROMPT, 5)
        self.assertEqual(
            sorted(cache["L2"]["references"]), ["longest_prefix", "session_sticky"]
        )
        for reference in cache["L2"]["references"].values():
            self.assertNumber(reference, 130 / PROMPT, 5)
        self.assertNumber(cache["capacity_loss"], 30 / PROMPT)
        self.assertNumber(cache["partition_loss"], 0.0)
        self.assertNumber(cache["routing_loss"], 50 / PROMPT)
        self.assertNumber(cache["efficiency"], (80 - 70) / (130 - 70))
        self.assertNumber(cache["miss_per_request"]["L0"], (PROMPT - 160) / 5, 5)
        self.assertNumber(cache["miss_per_request"]["L3"], (PROMPT - 80) / 5, 5)
        self.assertIn("approximate", cache["L3"]["source"])
        self.assertIn("test blocks of 10 tokens", cache["L0"]["source"])
        self.assertNotIn("L1_gpu", cache)

    def test_the_levels_replayed_in_processes_give_the_same_card(self):
        run = make_run(self.root)
        self.assertEqual(scorecard.analyze(run, jobs=4), scorecard.analyze(run))

    def test_the_window_leaves_the_warm_up_out_and_joins_by_request_id(self):
        window = self.card()["window"]
        self.assertNumber(window["seconds"], 100.0)
        self.assertNumber(window["requests"], 5, 5)
        self.assertNumber(window["joined"], 1.0, 5)
        self.assertIn("request id", window["joined"]["source"])

    def test_a_route_log_without_ids_is_matched_by_time_and_not_called_joined(self):
        run = make_run(self.root, route_ids=False)
        card = scorecard.analyze(run)
        # A match by time is a guess: said, not counted as joined, not replayed.
        self.assertNotIn("joined", card["window"])
        self.assertNumber(card["window"]["matched_by_time"], 1.0, 5)
        self.assertIn(
            "time and arrival order", card["window"]["matched_by_time"]["source"]
        )
        self.assertNotIn("L3", card["cache"])
        reasons = card["validity"]["reasons"]
        self.assertIn(
            "window.joined: the lines of router/route.log carry no request id of the client's "
            "requests: they are matched to the requests by time and arrival order, which is a guess",
            reasons,
        )
        self.assertIn(
            "cache.L3: router/route.log has no request ids, and its match by time is not "
            "replayed",
            reasons,
        )
        head = scorecard.render(card, "x").splitlines()[0]
        self.assertTrue(
            head.endswith("joined -   matched by time, not joined: 100.0%"), head
        )
        # With ids in the log the join is one, and says by what.
        joined = scorecard.analyze(make_run(self.root, "ids"))
        self.assertIn("by request id", joined["window"]["joined"]["source"])
        self.assertNotIn("matched_by_time", joined["window"])
        self.assertFalse([r for r in joined["validity"]["reasons"] if "guess" in r])

    def test_the_router_and_engine_counters_are_read_inside_the_window(self):
        card = self.card()
        cache = card["cache"]
        self.assertNumber(cache["L4"], 100 / PROMPT, 5)
        self.assertNumber(cache["estimate_error"], 20 / PROMPT, 5)
        self.assertNumber(cache["L5"], 80 / PROMPT, 5)
        self.assertNumber(cache["L5_gpu"], 70 / PROMPT, 5)
        self.assertNumber(cache["L5_router"], 80 / PROMPT, 5)
        self.assertNumber(cache["L5_client"], (PROMPT - 100) / PROMPT, 5)
        self.assertNumber(cache["model_gap"], 0.0)
        self.assertNumber(cache["efficiency_observed"], (80 - 70) / (130 - 70), 5)
        self.assertNotIn("efficiency_observed_gpu", cache)
        self.assertNumber(cache["miss_per_request"]["L5"], (PROMPT - 80) / 5, 5)
        self.assertNumber(card["info"]["estimate_under"], 1 / 5, 5)
        self.assertNumber(card["info"]["estimate_exact"], 3 / 5, 5)
        self.assertNumber(card["info"]["estimate_over"], 1 / 5, 5)
        decision = card["decision"]
        self.assertEqual(decision["policy"], "agentic")
        self.assertEqual(list(decision["branches"]), ["hit", "miss"])
        self.assertNumber(decision["branches"]["hit"], 3 / 5, 3)
        self.assertNumber(decision["branches"]["miss"], 2 / 5, 2)
        self.assertNumber(decision["prefix_match_ratio"], 2.5 / 5, 5)
        self.assertNumber(decision["selected_active_requests"]["hit"], 9 / 3, 3)

    def test_the_time_shares_and_the_load(self):
        card = self.card(max_num_seqs="8")
        self.assertNumber(card["controllable_share"], (0.2 + 0.1) / 0.5, 5)
        load = card["load"]
        self.assertNumber(load["queue_share"], 0.2 / 0.5, 5)
        self.assertNumber(load["idle_while_waiting"], 3 / 6, 6)
        self.assertNumber(
            load["empty_while_waiting"], 0.0, 6
        )  # both ranks always run something
        self.assertNumber(load["imbalance_p50"], 1.5, 4)
        self.assertNumber(load["imbalance_p90"], 2.0, 4)
        self.assertNumber(load["max_over_mean"]["waiting"]["p90"], 2.0, 4)
        self.assertNumber(load["max_over_mean"]["running"]["p50"], 4 / 3.5, 6)
        self.assertNumber(load["forward_max_over_mean"], 0.3 / 0.2, 2)
        self.assertIn("fewer than 8", load["idle_while_waiting"]["source"])
        # A unit that runs max_num_seqs requests is not idle: rank 1 runs 4.
        full = scorecard.analyze(make_run(self.root, "full", max_num_seqs="4"))
        self.assertNumber(full["load"]["idle_while_waiting"], 1 / 6, 6)

    def test_what_cannot_be_computed_is_left_out_and_named(self):
        cases = {
            ("chains", False): ("L0", "L1", "L2", "L3", "rr", "efficiency"),
            ("route", False): ("L3", "routing_loss", "efficiency", "model_gap"),
            ("kv_capacity_blocks", None): ("L1", "L2", "L3", "rr", "capacity_loss"),
            ("units", None): ("L1", "L2", "L3", "rr"),
            ("block_tokens", None): ("L1", "L2", "L3", "rr"),
            ("router", False): ("L4", "estimate_error"),
        }
        for (key, value), missing in cases.items():
            with self.subTest(key):
                card = scorecard.analyze(
                    make_run(self.root, f"without_{key}", **{key: value})
                )
                reasons = card["validity"]["reasons"]
                for name in missing:
                    self.assertNotIn(name, card["cache"])
                    self.assertTrue(
                        any(r.startswith(f"cache.{name}:") for r in reasons),
                        (name, reasons),
                    )
                self.assertTrue(card["validity"]["ok"], reasons)
                if key not in ("chains",):
                    self.assertNumber(card["cache"]["L0"], 160 / PROMPT, 5)
        # With one unit round-robin is the reference: no efficiency to speak of.
        card = scorecard.analyze(make_run(self.root, "one_unit", units=U0))
        self.assertNotIn("efficiency_observed", card["cache"])
        self.assertIn(
            "cache.efficiency_observed: round-robin reuses as much as the reference (L2 - rr)",
            card["validity"]["reasons"],
        )
        self.assertIn(
            f"cache.L3: a request went to {U1}, which is not one of config.md's units",
            card["validity"]["reasons"],
        )
        card = scorecard.analyze(make_run(self.root, "without_engine", engine=False))
        self.assertNotIn("controllable_share", card)
        self.assertEqual(card["load"], {})
        self.assertEqual(card["cache"]["L5"], card["cache"]["L5_router"])
        self.assertIn(
            "decision.regret: needs decision records", card["validity"]["reasons"]
        )

    def test_capacity_forms_and_the_lower_tier(self):
        pairs = scorecard.analyze(
            make_run(self.root, "pairs", kv_capacity_blocks=f"{U0}=6 {U1}=6")
        )
        self.assertNumber(pairs["cache"]["L3"], 80 / PROMPT, 5)
        free = scorecard.analyze(
            make_run(self.root, "free", kv_capacity_blocks="unbounded")
        )
        self.assertNumber(free["cache"]["L1"], 160 / PROMPT, 5)
        self.assertNumber(
            free["cache"]["L3"], 140 / PROMPT, 5
        )  # only r2 misses: B is on u1
        # 20 tokens to a KV block against 10 to a chain block: 3 KV blocks hold 6 chain blocks.
        scaled = scorecard.analyze(
            make_run(self.root, "scaled", kv_capacity_blocks="3", block_tokens="20")
        )
        self.assertNumber(scaled["cache"]["L3"], 80 / PROMPT, 5)
        self.assertNumber(scaled["cache"]["L1"], 130 / PROMPT, 5)
        # With a lower tier the blocks r4 pushes out of u0 come back for r5.
        tiered = scorecard.analyze(
            make_run(self.root, "tiered", lower_tier_blocks="100")
        )
        self.assertNumber(tiered["cache"]["L3"], 140 / PROMPT, 5)
        self.assertNumber(tiered["cache"]["L3_gpu"], 80 / PROMPT, 5)
        # The device tier: the engines' 70 lie where round-robin's 70 do, the reference has 130.
        self.assertNumber(tiered["cache"]["efficiency_observed_gpu"], 0.0, 5)
        # With the tiers below, round-robin recovers 100 (r5 finds 4, 5, 6 again) and the reference 160.
        self.assertNumber(tiered["cache"]["rr"], 100 / PROMPT, 5)
        self.assertNumber(
            tiered["cache"]["efficiency_observed"], (80 - 100) / (160 - 100), 5
        )
        # In one share group each unit sees what the other holds: r2 and r5 reuse blocks 1 and 2.
        grouped = scorecard.analyze(
            make_run(self.root, "grouped", share_groups=f"{U0}+{U1}")
        )
        self.assertNumber(grouped["cache"]["L3"], 120 / PROMPT, 5)
        self.assertNumber(grouped["cache"]["L3_gpu"], 80 / PROMPT, 5)
        bad = scorecard.analyze(make_run(self.root, "bad", kv_capacity_blocks="many"))
        self.assertIn(
            "cache.L1: config.md: kv_capacity_blocks is 'many', not a block count",
            bad["validity"]["reasons"],
        )

    def test_checks_on_the_data_withhold_the_verdict(self):
        run = make_run(self.root)
        scrapes = (run / "metrics/router.prom").read_text().split("# scrape_ts_ms")
        (run / "metrics/router.prom").write_text("# scrape_ts_ms".join(scrapes[:4]))
        card = scorecard.analyze(run)
        self.assertFalse(card["validity"]["ok"])
        self.assertIn(
            "check: metrics/router covers 20% of the window",
            card["validity"]["reasons"],
        )
        self.assertTrue(
            card["verdict"].startswith(
                "data insufficient for a verdict: metrics/router covers"
            )
        )
        # A route log that misses a request of the window: no L3, and it is said.
        run = make_run(self.root, "holes")
        lines = (run / "router/route.log").read_text().splitlines(True)
        (run / "router/route.log").write_text(
            "".join(line for line in lines if "r3" not in line)
        )
        card = scorecard.analyze(run)
        self.assertNumber(card["window"]["joined"], 4 / 5, 5)
        self.assertNotIn("L3", card["cache"])
        self.assertIn(
            "check: router/route.log covers 80.0% of the window's requests",
            card["validity"]["reasons"],
        )

    def test_scrapes_empty_or_cut_are_skipped_and_roles_follow_content_and_targets(
        self,
    ):
        run = make_run(self.root, targets="p0=prefill")
        (run / "metrics/prefill-0.prom.gz").rename(run / "metrics/p0.prom.gz")
        (run / "metrics/router.prom").rename(run / "metrics/front.prom")
        with gzip.open(run / "metrics/p0.prom.gz", "rt") as handle:
            text = handle.read()
        marks = text.split("# scrape_ts_ms ")
        # An empty scrape and one cut in the middle of a line, glued to the next mark.
        marks[2] = marks[2].split("\n")[0] + "\n"
        marks[3] = marks[3][: len(marks[3]) // 2].rstrip("\n")
        with gzip.open(run / "metrics/p0.prom.gz", "wt") as handle:
            handle.write("# scrape_ts_ms ".join(marks))
        (run / "metrics/other.prom").write_text(
            f"# scrape_ts_ms {(T0 + 20) * 1000}\nnode_load1 3\n"
        )
        card = scorecard.analyze(run)
        reasons = card["validity"]["reasons"]
        self.assertIn("metrics/p0: 2 empty or cut scrapes skipped", reasons)
        self.assertIn(
            "metrics/other: not read: neither the router's nor named in config.md's targets",
            reasons,
        )
        self.assertNumber(card["cache"]["L5"], 80 / PROMPT, 5)
        self.assertNumber(card["cache"]["L4"], 100 / PROMPT, 5)
        self.assertNumber(card["load"]["idle_while_waiting"], 3 / 4, 4)

    def test_errors_name_what_is_missing(self):
        for change, message in (
            ({"warmup_s": None, "model": None}, "the run block lacks model, warmup_s"),
            ({"bench_start_utc": "yesterday"}, "config.md: "),
            ({"warmup_s": "200"}, "bench start plus warm-up is not before bench end"),
        ):
            with self.subTest(message), self.assertRaises(rundir.RunError) as raised:
                scorecard.analyze(make_run(self.root, f"bad_{len(message)}", **change))
            self.assertIn(message, str(raised.exception))
        run = make_run(self.root, "no_marks")
        (run / "metrics/router.prom").write_text(ROUTER_END)
        with self.assertRaises(rundir.RunError) as raised:
            scorecard.analyze(run)
        self.assertIn("no '# scrape_ts_ms <unix ms>' line", str(raised.exception))

    def test_the_round_robin_run_beside_gives_the_measured_reference(self):
        make_run(self.root, "run_tiny_round_robin", policy="round_robin")
        card = self.card()
        self.assertNumber(card["cache"]["rr_measured"], 80 / PROMPT, 5)
        self.assertIn(
            "run_tiny_round_robin (measured, another run)",
            card["cache"]["rr_measured"]["source"],
        )
        self.assertNumber(card["cache"]["efficiency_measured"], 0.0)
        alone = scorecard.analyze(make_run(self.root, "elsewhere"))
        self.assertNotIn("rr_measured", alone["cache"])
        # A retry of the run has the same neighbour.
        again = scorecard.analyze(make_run(self.root, "run_tiny_agentic.retry1"))
        self.assertNumber(again["cache"]["rr_measured"], 80 / PROMPT, 5)

    def test_a_broken_round_robin_run_beside_leaves_its_number_out(self):
        """The other run's requests end in a line cut short, as a killed
        driver leaves them; then its metrics are of no known form."""
        other = make_run(self.root, "run_tiny_round_robin", policy="round_robin")
        requests = other / "bench/requests.jsonl"
        requests.write_text(requests.read_text() + '{"request_id": "r9", "t_st')
        lines = len(requests.read_text().splitlines())
        card = self.card()
        self.assertNotIn("rr_measured", card["cache"])
        self.assertNumber(card["cache"]["L3"], 80 / PROMPT)
        self.assertTrue(card["validity"]["ok"])
        self.assertTrue(
            [
                reason
                for reason in card["validity"]["reasons"]
                if reason.startswith(
                    "cache.rr_measured: run_tiny_round_robin cannot be read: "
                )
                and f"requests.jsonl:{lines}: not JSON" in reason
            ],
            card["validity"]["reasons"],
        )
        # Asked for itself, the broken run is an error that names file and line.
        with self.assertRaisesRegex(rundir.RunError, rf"requests.jsonl:{lines}: not"):
            scorecard.analyze(other)
        # An error of any kind in the other run: this run's rows are read first.
        own = rundir.read_requests(self.root / "run_tiny_agentic")
        with mock.patch.object(
            scorecard.rundir, "read_requests", side_effect=[own, KeyError("ttft_ms")]
        ):
            card = scorecard.analyze(self.root / "run_tiny_agentic")
        self.assertIn(
            "cache.rr_measured: run_tiny_round_robin cannot be read: 'ttft_ms'",
            card["validity"]["reasons"],
        )

    def test_rows_that_are_not_json_name_their_file_and_line(self):
        run = make_run(self.root, "cut")
        with gzip.open(run / "bench/chains.jsonl.gz", "rt") as handle:
            text = handle.read()
        with gzip.open(run / "bench/chains.jsonl.gz", "wt") as handle:
            handle.write(text + "[1, 2]\n")
        lines = len(text.splitlines()) + 1
        with self.assertRaisesRegex(
            rundir.RunError, rf"chains.jsonl.gz:{lines}: not a JSON object"
        ):
            scorecard.analyze(run)
        zipped = make_run(self.root, "zipped")
        whole = gzip.compress((zipped / "bench/requests.jsonl").read_bytes())
        (zipped / "bench/requests.jsonl").unlink()
        (zipped / "bench/requests.jsonl.gz").write_bytes(whole[: len(whole) // 2])
        with self.assertRaisesRegex(rundir.RunError, r"requests.jsonl.gz: cut after"):
            scorecard.analyze(zipped)
        self.assertEqual(cli.main(["analyze", str(zipped)]), 2)

    def test_the_routers_own_wait_and_its_miss_counter(self):
        card = self.card()
        for missing in (
            "overhead.dispatch_wait_ms: no mesh_router_dispatch_wait_seconds",
            "info.router_miss_by_reason: no mesh_route_miss_tokens_total",
        ):
            self.assertIn(missing, card["validity"]["reasons"])
        self.assertNotIn("router_miss_by_reason", card["info"])
        extra = (
            "# TYPE mesh_router_dispatch_wait_seconds histogram\n"
            'mesh_router_dispatch_wait_seconds_sum{{model="m"}} {wait}\n'
            'mesh_router_dispatch_wait_seconds_count{{model="m"}} {requests}\n'
            "# TYPE mesh_route_miss_tokens_total counter\n"
            'mesh_route_miss_tokens_total{{pool="prefill",reason="not_picked"}} {other}\n'
            'mesh_route_miss_tokens_total{{pool="prefill",reason="store"}} {store}\n'
            'mesh_route_miss_tokens_total{{pool="prefill",reason="uncached"}} {new}\n'
            'mesh_route_miss_tokens_total{{pool="decode",reason="uncached"}} {decode}\n'
        )

        def newer(name: str, **change) -> dict:
            """The tiny run from a router that has the two series. 5 requests
            of the window: 0.25 s of wait; 30, 10 and 60 tokens missed."""
            path = make_run(self.root, name, **change) / "metrics/router.prom"
            text = path.read_text()
            for requests, values in (
                (
                    10,
                    {"wait": 1.0, "other": 100, "store": 100, "new": 100, "decode": 1},
                ),
                (
                    15,
                    {
                        "wait": 1.25,
                        "other": 130,
                        "store": 110,
                        "new": 160,
                        "decode": 999,
                    },
                ),
            ):
                line = f'mesh_router_requests_total{{model="m"}} {requests}\n'
                self.assertIn(line, text)
                text = text.replace(
                    line, line + extra.format(requests=requests, **values)
                )
            path.write_text(text)
            return scorecard.analyze(path.parents[1])

        card = newer("newer")
        self.assertNumber(card["overhead"]["dispatch_wait_ms"], 50.0, 5)
        # Of a time to first token of 0.5 s.
        self.assertNumber(card["overhead"]["dispatch_wait_share"], 0.1, 5)
        self.assertEqual(
            {
                k: (round(v["value"], 9), v["n"])
                for k, v in card["info"]["router_miss_by_reason"].items()
            },
            {"not_picked": (0.3, 30), "store": (0.1, 10), "uncached": (0.6, 60)},
        )
        self.assertFalse(
            [r for r in card["validity"]["reasons"] if "dispatch_wait" in r]
        )
        self.assertFalse([r for r in card["validity"]["reasons"] if "router_miss" in r])
        # Without the engines' scrapes there is no time to first token to set it against.
        # The share needs the client's times alone, not the engines' scrapes.
        bare = newer("bare", engine=False)
        self.assertNumber(bare["overhead"]["dispatch_wait_share"], 0.1, 5)

    def test_the_routers_view_of_the_load_against_the_engines(self):
        key = "load.view_correlation: "
        self.assertIn(
            key + "no mesh_worker_prefill_tokens in the scrapes",
            self.card()["validity"]["reasons"],
        )
        # What the router holds for rank 0 and rank 1 at the six scrapes; the
        # engine's queues are QUEUED of the fixture.
        held = ((120, 300), (0, 20), (40, 50), (0, 380), (0, 0), (30, 30))

        def viewed(name: str, **change) -> Path:
            run = make_run(self.root, name, **change)
            path = run / "metrics/router.prom"
            text = path.read_text()
            for at, (first, second) in zip(SCRAPE_AT, held):
                mark = f"# scrape_ts_ms {(T0 + at) * 1000}\n"
                self.assertEqual(text.count(mark), 1)
                lines = "# TYPE mesh_worker_prefill_tokens gauge\n"
                lines += (
                    f'mesh_worker_prefill_tokens{{worker="http://p:1@0"}} {first}\n'
                )
                lines += (
                    f'mesh_worker_prefill_tokens{{worker="http://p:1@1"}} {second}\n'
                )
                text = text.replace(mark, mark + lines)
            path.write_text(text)
            return run

        run = viewed("viewed")
        load = scorecard.analyze(run)["load"]
        pairs = [(h[rank], q[rank]) for rank in (0, 1) for h, q in zip(held, QUEUED)]
        # |120 - 100| + |40 - 50| + |20 - 0| + |380 - 400| + |30 - 10| over 12 samples.
        self.assertNumber(load["view_gap_tokens"], 90 / 12, 12)
        self.assertNumber(load["view_gap_share"], 90 / 940, 12)
        self.assertNumber(
            load["view_correlation"], statistics.correlation(*zip(*pairs)), 12
        )
        self.assertGreater(load["view_correlation"]["value"], 0.99)
        # A second engine target: which worker it is, nothing says.
        shutil.copy(
            run / "metrics/prefill-0.prom.gz", run / "metrics/prefill-1.prom.gz"
        )
        self.assertIn(
            key + "which engine unit each router worker is, is known only for the DP "
            "ranks of one engine (2 engine scrape targets)",
            scorecard.analyze(run)["validity"]["reasons"],
        )
        self.assertIn(
            key + "the backend's engines have no gauge of queued prefill tokens",
            scorecard.analyze(viewed("other", backend="vllm"))["validity"]["reasons"],
        )

    def test_a_chain_is_looked_up_at_admission_where_the_prefill_speed_is_known(self):
        # r3 continues r2. Sent 0.1 s after it, before r2's first token, it
        # waits 5 s for its own: an engine admits it long after r2 computed.
        run = make_run(self.root, "queued")
        path = run / "bench/requests.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        r2 = next(row for row in rows if row["request_id"] == "r2")
        for row in rows:
            if row["request_id"] == "r3":
                row |= {
                    "t_start_ms": r2["t_start_ms"] + 100,
                    "ttft_ms": 5000.0,
                    "e2e_ms": 7000.0,
                }
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        card = scorecard.analyze(run)
        # The engines computed 40 tokens a request in 0.1 s: r3 is admitted
        # 0.1 s before its first token, and reuses r2's blocks as before.
        self.assertNumber(card["cache"]["L0"], 160 / PROMPT, 5)
        self.assertIn(
            "a request looks its chain up at its admission (its first token less its prefill, "
            "at the engines' 400 tokens a second) and its blocks enter at its first token",
            card["cache"]["L0"]["source"],
        )
        self.assertTrue(
            card["cache"]["L0_at_start"]["source"].endswith(
                "a request's blocks enter at its start"
            )
        )
        # Where the client's cached tokens are the engines' own (80 of 280 here),
        # a request's prefill is taken from its own count: r3 computes 10 tokens
        # in 25 ms, and with its first token 50 ms after r2's it is admitted after
        # it; by the mean prefill of 100 ms it would be admitted before.
        cached = {"r1": 40, "r3": 40}
        for row in rows:
            row["cached_tokens"] = cached.get(row["request_id"], 0)
            if row["request_id"] == "r3":
                row |= {"ttft_ms": 450.0}
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        own = scorecard.analyze(run)
        self.assertNumber(own["cache"]["L5_client"], 80 / PROMPT, 5)
        self.assertNumber(own["cache"]["L0"], 160 / PROMPT, 5)
        # Without the engines' prefill time the lookup is at the start: r3 finds
        # the two blocks of the warm-up alone, and the card says what it did.
        blind = scorecard.analyze(make_run(self.root, "blind", engine=False))
        self.assertIn(
            "a request looks its chain up at its start and its blocks enter at its first token",
            blind["cache"]["L0"]["source"],
        )
        self.assertIn(
            "cache: the engines' prefill time is not known: a request's chain is looked up "
            "when it is sent, not when it is admitted; where requests queue the levels read low",
            blind["validity"]["reasons"],
        )
        self.assertFalse(
            [r for r in card["validity"]["reasons"] if "prefill time is not known" in r]
        )

    def test_work_in_flight_on_a_light_run_is_not_an_imbalance(self):
        """Nobody waits; one rank or the other has prefill tokens in flight."""

        def light(name: str, waiting: str) -> dict:
            run = make_run(self.root, name)
            path = run / "metrics/prefill-0.prom.gz"
            with gzip.open(path, "rt") as handle:
                text = handle.read()
            text, count = re.subn(
                r'(dp_rank="0",state="waiting"\}) \d+', rf"\1 {waiting}", text
            )
            self.assertEqual(count, 6)
            text = re.sub(r'(dp_rank="1",state="waiting"\}) \d+', r"\1 0", text)
            with gzip.open(path, "wt") as handle:
                handle.write(text)
            return scorecard.analyze(run, ladder=False)

        for name, waiting in (("idle", "0"), ("blip", "0.4")):
            card = light(name, waiting)
            load = card["load"]
            self.assertNumber(load["idle_while_waiting"], 0.0, 6)
            self.assertNotIn("imbalance_p90", load)
            self.assertNotIn("queued_prefill_tokens", load["max_over_mean"])
            self.assertIn("running", load["max_over_mean"])
            self.assertIn(
                "load.imbalance_p90: no scrape shows a queue, a request waiting in the pool: "
                "the spread of the work in flight is not a finding",
                card["validity"]["reasons"],
            )
            self.assertEqual(card["series"]["idle_while_waiting"], [0.0] * 6)
            self.assertEqual(card["series"]["imbalance"], [None] * 6)
        # One request waiting through every scrape is a queue.
        busy = light("busy", "1")
        self.assertNumber(busy["load"]["idle_while_waiting"], 1.0, 6)
        self.assertEqual(
            busy["load"]["imbalance_p90"]["n"], 4
        )  # the scrapes with queued tokens

    def test_few_scrapes_and_engines_above_the_bound_are_named(self):
        run = make_run(self.root, "early")
        path = run / "metrics/prefill-0.prom.gz"
        with gzip.open(path, "rt") as handle:
            text = handle.read()
        # 200 + 10 of the window's 280 prompt tokens reused: more than L0's 160.
        self.assertEqual(text.count("cached_tokens_total 4070\n"), 1)
        with gzip.open(path, "wt") as handle:
            handle.write(
                text.replace("cached_tokens_total 4070\n", "cached_tokens_total 4200\n")
            )
        reasons = scorecard.analyze(run)["validity"]["reasons"]
        self.assertIn(
            "cache.L0: the engines report more reuse (75.00%) than this bound (57.14%): "
            "the times of the replay's lookups and of its "
            "blocks are estimates; with every block in from its request's start the bound is 57.14%",
            reasons,
        )
        few = "load.idle_while_waiting, load.imbalance: 6 scrapes of the gauges in the window: a coarse sample"
        self.assertIn(few, reasons)
        with mock.patch.object(scorecard, "MIN_LOAD_SCRAPES", 6):
            card = scorecard.analyze(make_run(self.root, "enough"))
        self.assertFalse([r for r in card["validity"]["reasons"] if "scrapes of" in r])
        self.assertFalse([r for r in card["validity"]["reasons"] if "this bound" in r])

    def test_the_command_writes_the_card_and_prints_the_text(self):
        run = make_run(self.root)
        out = self.root / "out"
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            self.assertEqual(cli.main(["analyze", str(run), "--output", str(out)]), 0)
        card = json.loads((out / "scorecard.json").read_text())
        self.assertEqual(
            list(card),
            [
                "run",
                "window",
                "controllable_share",
                "cache",
                "load",
                "info",
                "decision",
                "overhead",
                "series",
                "validity",
                "verdict",
                "thresholds",
            ],
        )
        # What the verdict calls small or large is on the card and in its text.
        rules = (
            "routing is not the bottleneck below a controllable share of 25%; a loss is large "
            "above 5% of the tokens the lower level computes; the replay model is off above 3 "
            "points or 10% of the tokens the engines compute; the load is uneven above 10% "
            "idle-while-waiting or an imbalance P90 of 2, at the scrapes where a request "
            "waits in the pool"
        )
        self.assertEqual(card["thresholds"]["said"], rules)
        self.assertEqual(
            card["thresholds"]["large_loss_of_computed"], scorecard.LARGE_LOSS
        )
        self.assertEqual(len(card["thresholds"]), 8)
        # The load over the window, a bucket per scrape of the six: a rank
        # idle while the other waits at the first, fourth and sixth; the
        # queued tokens of QUEUED as max / mean.
        series = card["series"]
        self.assertEqual(series["seconds"], [12.0, 32.0, 52.0, 72.0, 92.0, 102.0])
        self.assertEqual(series["idle_while_waiting"], [1.0, 0.0, 0.0, 1.0, 0.0, 1.0])
        self.assertEqual(series["imbalance"], [1.5, None, 1.0, 2.0, None, 1.5])
        self.assertEqual(series["bucket_s"], 20.0)
        self.assertEqual(
            card["run"],
            {
                "scene": "tiny",
                "policy": "agentic",
                "backend": "atom",
                "model": "m",
                "pool": "prefill",
                "units": [U0, U1],
            },
        )
        # What `compare` tells configurations and their hosts and builds by.
        said = {"config": "tiny-a", "commit": "router abc, engine def", "nodes": "P=g1"}
        named = scorecard.analyze(make_run(self.root, "named", **said), ladder=False)
        self.assertEqual({k: named["run"][k] for k in said}, said)
        self.assertEqual(
            scorecard.analyze(make_run(self.root, "bare", units=None), ladder=False)[
                "run"
            ]["units"],
            [],
        )
        text = printed.getvalue()
        self.assertEqual(text, (out / "scorecard.txt").read_text())
        for line in (
            "ROUTING SCORECARD  run_tiny_agentic   window 100 s   requests 5   joined 100.0%",
            "controllable share      P queue + P compute / TTFT                 60.0%",
            "cache   L0 ideal        unbounded shared cache                    57.14%",
            "        L3 routed       router's picks, same caches               28.57%   routing loss    17.86 pt",
            "        cache efficiency  (L3 - RR) / (L2 - RR)                     0.17   RR 25.00%   with L5 for L3 0.17   device tier -",
            "load    idle-while-waiting share                                   50.0%   with nothing running on the idle unit 0.0%",
            "        imbalance max/mean  P50 / P90                          1.50 / 2.00",
            "info    estimate exact / under / over                          60% / 20% / 20%",
            "decision  branches agentic: hit / miss                         60% / 40%",
            "VERDICT  capacity is short: L0 - L1 is 10.7 points; add KV capacity or a lower tier",
            f"thresholds  {rules}",
        ):
            self.assertIn(line, text)
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            self.assertEqual(cli.main(["analyze", str(self.root / "nowhere")]), 2)
        self.assertIn("config.md is missing", errors.getvalue())


class PartsTest(unittest.TestCase):
    def test_time_alignment_gives_each_line_the_oldest_request_without_one(self):
        requests = [
            {"request_id": name, "t_start_ms": at}
            for name, at in (("a", 0), ("b", 100), ("c", 5000))
        ]
        rows = [
            {"pool": "prefill", "request_id": None, "ts": 0.2, "unit": "x"},
            {"pool": "decode", "request_id": None, "ts": 0.25, "unit": "d"},
            {"pool": "prefill", "request_id": None, "ts": 0.3, "unit": "y"},
            {"pool": "prefill", "request_id": None, "ts": 4.0, "unit": "z"},
        ]
        placement, how = scorecard.join_route(rows, requests, "prefill")
        # The router's clock has whole seconds: the line at 4.0 may be c's, which started at 5.0.
        self.assertEqual(
            (placement, how), ({"a": "x", "b": "y", "c": "z"}, "time and arrival order")
        )
        rows[3]["ts"] = 4.5
        self.assertEqual(
            scorecard.join_route(rows, requests, "prefill")[0], {"a": "x", "b": "y"}
        )
        rows[0]["request_id"], rows[2]["request_id"] = "b", "a"
        self.assertEqual(
            scorecard.join_route(rows, requests, "prefill"),
            ({"b": "x", "a": "y"}, "request id"),
        )

    def test_session_requests_that_changed_their_worker(self):
        def card_of(text: str) -> scorecard.Card:
            router, card = rundir.Target("router"), scorecard.Card()
            router.increase = parse(text)[2]
            scorecard.session_switches(card, [router], "prefill")
            return card

        branches = "# TYPE mesh_route_branch_total counter\n" + "".join(
            f'mesh_route_branch_total{{pool="{pool}",policy="dp_sticky",branch="{branch}"}} {count}\n'
            for pool, branch, count in (
                ("prefill", "hit", 880),
                ("prefill", "inherit", 100),
                ("prefill", "new", 20),
                ("prefill", "no_session", 500),
                ("decode", "hit", 1000),
            )
        )
        changes = "# TYPE mesh_session_worker_change_total counter\n" + "".join(
            f'mesh_session_worker_change_total{{pool="{pool}",reason="{reason}"}} {count}\n'
            for pool, reason, count in (
                ("prefill", "rebind", 30),
                ("prefill", "expired", 20),
                ("decode", "rebind", 999),
            )
        )
        decision = card_of(branches + changes).data["decision"]
        got = {"total": decision["session_switch_rate"]} | decision["session_switches"]
        self.assertEqual(
            {k: (round(v["value"], 9), v["n"]) for k, v in got.items()},
            {"total": (0.05, 1000), "rebind": (0.03, 30), "expired": (0.02, 20)},
        )
        key = "decision.session_switch_rate: "
        self.assertEqual(
            card_of(branches).reasons,
            [
                key + "no mesh_session_worker_change_total series: no session request "
                "changed its worker, or the router does not count it"
            ],
        )
        self.assertEqual(
            card_of(branches.replace("dp_sticky", "agentic") + changes).reasons,
            [key + "mesh_route_branch_total has no session requests of dp_sticky"],
        )

    def test_the_queue_share_over_the_window(self):
        """Two ranks scraped every 10 s for 80 s, three scrapes to a bucket."""
        queue = "atom:request_queue_time_seconds"
        engine = rundir.Target("prefill-0")
        # Requests leaving the queue and the seconds they spent in it, so far.
        done = (0, 2, 4, 4, 8, 8, 8, 9, 9)
        spent = (0.0, 0.2, 0.4, 0.4, 1.6, 1.6, 1.6, 2.6, 2.6)
        for index in range(9):
            text = "".join(
                f'atom:scheduler_requests{{dp_rank="{rank}",state="waiting"}} {index % 2 * rank}\n'
                f'atom:scheduler_requests{{dp_rank="{rank}",state="running"}} 1\n'
                f'atom:dp_queued_prefill_tokens{{rank="{rank}"}} {100 * (index % 2) * (rank or index == 5)}\n'
                f'{queue}_sum{{dp_rank="{rank}"}} {spent[index] / 2}\n'
                f'{queue}_count{{dp_rank="{rank}"}} {done[index] / 2}\n'
                for rank in (0, 1)
            )
            engine.add(T0 + 10.0 * index, text, ("atom:", queue))
        # A first token every 5 s after 0.5 s (to 40 s), then after 2 s.
        window = [
            {"t_start_ms": (T0 + at) * 1000, "ttft_ms": 500.0 if at < 40 else 2000.0}
            for at in range(1, 80, 5)
        ]
        card, names = scorecard.Card(), scorecard.ENGINES["atom"]
        config = {"start": float(T0) - 20, "warmup_s": 20.0}
        with mock.patch.object(scorecard, "SERIES_BUCKETS", 4):
            scorecard.load_series(card, config, names, [engine], window)
        series = card.data["series"]
        self.assertEqual(series["bucket_s"], 30.0)
        self.assertEqual(series["seconds"], [15.0, 45.0, 70.0])
        # 0.4 s for 4 requests of a 0.5 s TTFT; 1.2 s for 4 of 1.25 s (two
        # of 0.5 s, four of 2 s...); then 1 s for one request of 2 s.
        took = [
            w["ttft_ms"] / 1000
            for w in window
            if 30 <= (w["t_start_ms"] + w["ttft_ms"]) / 1000 - T0 < 60
        ]
        self.assertEqual(
            series["queue_share"],
            [
                round(0.1 / 0.5, 6),
                round(0.3 / (sum(took) / len(took)), 6),
                round(1.0 / 2.0, 6),
            ],
        )
        # Rank 1 waits at every other scrape while rank 0 does not.
        self.assertEqual(
            series["idle_while_waiting"],
            [round(1 / 3, 6), round(2 / 3, 6), round(1 / 3, 6)],
        )
        # Rank 1 alone has a queue at the odd scrapes, but at the sixth both have: the median.
        self.assertEqual(series["imbalance"], [2.0, 1.5, 2.0])

    def test_targets_scraped_half_an_interval_apart_are_not_added_up(self):
        """Two engines scraped every 2 s, one a second after the other, each
        with one request waiting and one running at every scrape."""
        names = scorecard.ENGINES["vllm"]
        text = "vllm:num_requests_waiting 1\nvllm:num_requests_running 1\n"
        engines = [rundir.Target("prefill-0"), rundir.Target("prefill-1")]
        for index in range(6):
            for late, engine in enumerate(engines):
                engine.add(T0 + 2.0 * index + late, text, ("vllm:",))
        rows = scorecard.ticks(engines, names["waiting"], names["unit"], keyed=True)
        self.assertEqual(len(rows), 5)  # the first scrape of the first engine is alone
        self.assertEqual(sorted(rows), list(range(min(rows), min(rows) + 5)))
        for row in rows.values():
            self.assertEqual(sorted(row.values()), [1.0, 1.0])
        card = scorecard.Card()
        scorecard.engine_load(card, {}, names, engines, "2 scrape targets")
        load = card.data["load"]
        self.assertEqual(load["imbalance_p90"]["value"], 1.0)
        self.assertEqual(load["max_over_mean"]["running"]["p90"]["value"], 1.0)
        self.assertEqual(
            (load["idle_while_waiting"]["value"], load["idle_while_waiting"]["n"]),
            (0.0, 5),
        )

    def test_a_tick_holds_one_scrape_of_a_target_and_all_its_series(self):
        gauge = ("atom:scheduler_requests", {"state": "waiting"})
        engine = rundir.Target("prefill-0")
        scrape = (
            'atom:scheduler_requests{{dp_rank="0",pp_rank="0",state="waiting"}} {0}\n'
            'atom:scheduler_requests{{dp_rank="0",pp_rank="1",state="waiting"}} {0}\n'
            'atom:scheduler_requests{{dp_rank="1",pp_rank="0",state="waiting"}} 5\n'
        )
        # Every 10 s, and once more 3 s after the second scrape.
        for at, value in ((0, 1), (10, 2), (13, 3), (20, 4), (30, 5), (40, 6)):
            engine.add(T0 + float(at), scrape.format(value), ("atom:",))
        rows = scorecard.ticks([engine], gauge, ("dp_rank",))
        # The series of a scrape add up per unit; the later scrape of a tick counts.
        self.assertEqual(
            [row[("prefill-0", "0")] for row in rows], [2.0, 6.0, 8.0, 10.0, 12.0]
        )
        self.assertEqual([row[("prefill-0", "1")] for row in rows], [5.0] * 5)

    def test_waiting_and_running_are_paired_by_tick(self):
        """The second of four scrapes has no running gauge: the headline and
        the series count the three scrapes that have both."""
        names = scorecard.ENGINES["atom"]
        engine = rundir.Target("prefill-0")
        # Rank 1 waits at the second and at the last scrape; rank 0 never does
        # and runs nothing at the last one.
        for index, (waits, runs) in enumerate(((0, 1), (1, None), (0, 1), (1, 0))):
            text = (
                'atom:scheduler_requests{dp_rank="0",state="waiting"} 0\n'
                f'atom:scheduler_requests{{dp_rank="1",state="waiting"}} {waits}\n'
            )
            if runs is not None:
                text += "".join(
                    f'atom:scheduler_requests{{dp_rank="{rank}",state="running"}} {runs}\n'
                    for rank in (0, 1)
                )
            engine.add(T0 + 10.0 * index, text, ("atom:",))
        card = scorecard.Card()
        config = {"start": float(T0) - 20, "warmup_s": 20.0}
        scorecard.engine_load(card, config, names, [engine], "1 scrape target")
        scorecard.load_series(card, config, names, [engine], [])
        load = card.data["load"]
        for key in ("idle_while_waiting", "empty_while_waiting"):
            self.assertEqual((load[key]["value"], load[key]["n"]), (1 / 3, 3), key)
        self.assertEqual(
            card.data["series"]["idle_while_waiting"], [0.0, None, 0.0, 1.0]
        )

    def test_percentiles_and_stage_means(self):
        values = list(range(100, 0, -1))
        self.assertEqual(scorecard.percentile(values, 0.5), 51)
        self.assertEqual(scorecard.percentile(values, 0.9), 91)
        self.assertEqual(scorecard.percentile([7], 0.9), 7)
        target = rundir.Target("p0")
        target.increase = {
            ("h_sum", '{pp_rank="0",tp_rank="0"}'): 1.0,
            ("h_sum", '{pp_rank="0",tp_rank="1"}'): 1.0,
            ("h_count", '{pp_rank="0",tp_rank="0"}'): 2.0,
            ("h_count", '{pp_rank="0",tp_rank="1"}'): 2.0,
            ("h_sum", '{pp_rank="1",tp_rank="0"}'): 4.0,
            ("h_count", '{pp_rank="1",tp_rank="0"}'): 4.0,
        }
        # A request passes both stages: 0.5 s in the first, 1 s in the second.
        self.assertEqual(scorecard.mean_of([target], "h", stage="pp_rank"), (1.5, 4.0))
        self.assertEqual(scorecard.mean_of([target], "h", pp_rank="1"), (1.0, 4.0))
        self.assertIsNone(scorecard.mean_of([target], "missing"))


class VerdictTest(unittest.TestCase):
    """The rows of the verdict, one question after the other."""

    def verdict(self, **numbers) -> str:
        card = scorecard.Card()
        base = {
            "controllable_share": 0.6,
            "cache.L0": 0.97,
            "cache.L1": 0.97,
            "cache.L2": 0.97,
        }
        base |= {
            "cache.L3": 0.969,
            "cache.L5": 0.969,
            "load.idle_while_waiting": 0.02,
            "load.imbalance_p90": 1.3,
        }
        for path, value in (
            base | {k.replace("__", "."): v for k, v in numbers.items()}
        ).items():
            if value is not None:
                card.put(path, scorecard.number(value, 1, "test"))
        return scorecard.verdict(card)

    def test_each_question_in_its_order(self):
        self.assertIn(
            "routing is close to the reference: L2 - L3 is 0.10 points", self.verdict()
        )
        self.assertIn(
            "bottleneck is not routing: routing controls 20%",
            self.verdict(controllable_share=0.2),
        )
        self.assertIn(
            "fix the replay model first: it expects 96.9%", self.verdict(cache__L5=0.93)
        )
        # Half a point is 14% of the 3.6% the engines compute: the model is off.
        self.assertIn("fix the replay model first", self.verdict(cache__L5=0.964))
        self.assertIn("routing is close", self.verdict(cache__L5=0.967))
        self.assertIn(
            "capacity is short: L0 - L1 is 0.5 points",
            self.verdict(
                cache__L1=0.965, cache__L2=0.965, cache__L3=0.964, cache__L5=0.964
            ),
        )
        self.assertIn(
            "cut into too many units: L1 - L2 is 0.5 points",
            self.verdict(cache__L2=0.965, cache__L3=0.964, cache__L5=0.964),
        )
        weak = {"cache__L3": 0.95, "cache__L5": 0.95}
        self.assertIn(
            "affinity is too weak: L2 - L3 is 2.00 points", self.verdict(**weak)
        )
        self.assertIn(
            "the router's view is off: it estimated 99.0%",
            self.verdict(**weak, cache__L4=0.99),
        )
        self.assertIn("affinity is too weak", self.verdict(**weak, cache__L4=0.951))
        self.assertIn(
            "affinity is too strong or the load view is stale",
            self.verdict(load__idle_while_waiting=0.3),
        )
        self.assertIn("imbalance P90 2.50", self.verdict(load__imbalance_p90=2.5))

    def test_without_a_route_log_the_engines_reuse_stands_in(self):
        self.assertIn(
            "L2 - L5 (routing loss and model gap together, no L3) is 0.10 points",
            self.verdict(cache__L3=None),
        )
        self.assertIn(
            "either routing loses reuse or the replay model is off",
            self.verdict(cache__L3=None, cache__L5=0.95),
        )
        self.assertIn(
            "more than the 97.0% of a cache without bound",
            self.verdict(cache__L3=None, cache__L5=0.99),
        )

    def test_reuse_from_a_lower_tier_instead_of_in_place_is_said(self):
        loaded = {"cache__L2_gpu": 0.967, "cache__L5_gpu": 0.67}
        clause = "in the device tier alone the engines reuse 67.0% where the reference reuses 96.7%"
        for load in ({}, {"load__idle_while_waiting": 0.3}):
            tiered = self.verdict(**loaded, **load)
            self.assertIn(
                "the reading hangs on what a load costs: L2 - L3 is 0.10 points "
                f"with loads counted as reuse, but {clause}",
                tiered,
            )
            self.assertIn(f"idle-while-waiting {30 if load else 2}%", tiered)
            # Neither close to the reference nor too strong: the units do not hold the blocks.
            self.assertNotIn("routing is close", tiered)
            self.assertNotIn("too strong", tiered)
        weak = self.verdict(cache__L3=0.95, cache__L5=0.95, **loaded)
        self.assertIn("affinity is too weak: L2 - L3 is 2.00 points", weak)
        self.assertIn(f"stickiness; {clause}", weak)
        for same in (
            {"cache__L2_gpu": 0.88, "cache__L5_gpu": 0.95},
            {"cache__L2_gpu": 0.967},
            {"cache__L2_gpu": 0.967, "cache__L5_gpu": 0.966},
        ):
            self.assertIn("routing is close to the reference", self.verdict(**same))
            self.assertNotIn("device tier", self.verdict(**same))
            self.assertIn(
                "too strong", self.verdict(**same, load__idle_while_waiting=0.3)
            )

    def test_a_level_above_the_one_over_it_fails_a_check(self):
        def card_of(**numbers):
            card = scorecard.Card()
            for key, value in numbers.items():
                card.put(f"cache.{key}", scorecard.number(value, 1, "test"))
            scorecard.ladder_order(card)
            return card

        inverted = card_of(L0=0.84, L1=0.52, L2=0.84)
        self.assertFalse(inverted.ok)
        self.assertEqual(
            " | ".join(inverted.reasons),
            "check: the ladder is inverted: L2 84.00% is above L1 52.00%, which the levels "
            "rule out: the replay does not hold for this run",
        )
        self.assertFalse(card_of(L0=0.9, L1=0.95).ok)
        # A hair is not an inversion: under 5% of what the upper level computes.
        self.assertTrue(card_of(L0=0.9675, L1=0.96751, L2=0.9680).ok)
        self.assertTrue(card_of(L0=0.9, L2=0.99).ok)  # nothing between them to compare
        # L2 is a reference, not a bound: routing above it is said, and fails nothing.
        above = card_of(L0=0.9, L1=0.9, L2=0.88, L3=0.89, routing_loss=-0.01)
        self.assertTrue(above.ok)
        self.assertEqual(
            " | ".join(above.reasons),
            "cache.routing_loss: negative: the router's placements reuse more than the "
            "reference's. L2 is the better of two placement rules, not a bound on what "
            "routing can reach",
        )
        self.assertEqual(card_of(L2=0.88, L3=0.87, routing_loss=0.01).reasons, [])

    def test_engines_above_the_bound_are_explained(self):
        def reasons(**numbers):
            card = scorecard.Card()
            for key, value in numbers.items():
                card.put(f"cache.{key}", scorecard.number(value, 1, "test"))
            scorecard.bound_below_engines(card)
            return card.reasons

        why = (
            "cache.L0: the engines report more reuse (96.81%) than this bound (96.75%): "
            "the times of the replay's lookups and of its "
            "blocks are estimates"
        )
        self.assertEqual(reasons(L0=0.9675, L5=0.9681), [why])
        self.assertEqual(
            reasons(L0=0.9675, L5=0.9681, L0_at_start=0.968),
            [
                why
                + "; with every block in from its request's start the bound is 96.80%"
            ],
        )
        self.assertEqual(reasons(L0=0.9675, L5=0.9675, L0_at_start=0.968), [])
        self.assertEqual(reasons(L0=0.9675, L5=0.96), [])
        self.assertEqual(reasons(L5=0.96), [])
        self.assertEqual(reasons(L0=0.96), [])

    def test_what_is_unknown_is_said(self):
        self.assertIn(
            "routing controls is unknown", self.verdict(controllable_share=None)
        )
        self.assertIn(
            "the prefill queue alone is 10%",
            self.verdict(controllable_share=None, load__queue_share=0.1),
        )
        self.assertIn(
            "routing is close",
            self.verdict(controllable_share=None, load__queue_share=0.4),
        )
        self.assertIn(
            "needs the replay (L0) and the engines' reuse (L5)",
            self.verdict(cache__L0=None),
        )
        self.assertIn(
            "the partition reference L2 is missing",
            self.verdict(cache__L1=None, cache__L2=None),
        )
        card = scorecard.Card()
        card.fail("metrics/router has a gap of 60 s")
        self.assertEqual(
            scorecard.verdict(card),
            "data insufficient for a verdict: metrics/router has a gap of 60 s",
        )


if __name__ == "__main__":
    unittest.main()
