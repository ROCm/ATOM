# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The readers of a run directory and the replay of its requests."""

import gzip
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / ".github/scripts/atomesh/observability"
sys.path[:0] = [str(SCRIPTS), str(Path(__file__).resolve().parent)]

from doctor import cache_model, replay, rundir
from mesh_doctor_run import CONFIG, PROMPT, REQUESTS, T0, U0, U1, make_run


class ReadersTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def test_the_run_block_of_config_md(self):
        config = rundir.read_config(make_run(self.root, notes="a: b"))
        self.assertEqual(
            (config["start"], config["end"], config["warmup_s"]), (T0, T0 + 110, 10.0)
        )
        self.assertEqual(config["units"], f"{U0} {U1}")
        self.assertEqual(config["notes"], "a: b")
        (self.root / "bare").mkdir()
        (self.root / "bare/config.md").write_text("# no block\n\n```\nscene: x\n```\n")
        for run, message in (
            (self.root / "bare", "has no ```run block"),
            (self.root / "nowhere", "config.md is missing"),
            (
                make_run(self.root, "short", warmup_s=None, model=None),
                "the run block lacks model, warmup_s",
            ),
            (make_run(self.root, "when", bench_start_utc="yesterday"), "config.md: "),
            (
                make_run(self.root, "late", warmup_s="200"),
                "bench start plus warm-up is not before bench end",
            ),
        ):
            with self.subTest(message), self.assertRaises(rundir.RunError) as raised:
                rundir.read_config(run)
            self.assertIn(message, str(raised.exception))

    def test_metrics_are_read_inside_the_window_by_role(self):
        run = make_run(self.root, targets="p0=prefill")
        (run / "metrics/prefill-0.prom.gz").rename(run / "metrics/p0.prom.gz")
        (run / "metrics/router.prom").rename(run / "metrics/front.prom")
        with gzip.open(run / "metrics/p0.prom.gz", "rt") as handle:
            marks = handle.read().split("# scrape_ts_ms ")
        # An empty scrape, and one cut in the middle of a line and so glued to the next mark.
        marks[2] = marks[2].split("\n")[0] + "\n"
        marks[3] = marks[3][: len(marks[3]) // 2].rstrip("\n")
        with gzip.open(run / "metrics/p0.prom.gz", "wt") as handle:
            handle.write("# scrape_ts_ms ".join(marks))
        (run / "metrics/other.prom").write_text(
            "# scraped_at 2026-11-30T00:53:40Z\nnode_load1 3\n"
        )
        config = rundir.read_config(run)
        wanted = ("atom:scheduler_requests",)
        targets = rundir.read_metrics(run, config, T0 + 10, T0 + 110, wanted)
        front, other, engine = targets
        self.assertEqual(
            [(t.name, t.role) for t in targets],
            [("front", "router"), ("other", None), ("p0", "prefill")],
        )
        self.assertEqual(other.times, [T0 + 20.0])
        self.assertEqual(front.times, [T0 + at for at in (12, 32, 52, 72, 92, 108)])
        self.assertEqual(
            front.increase[
                ("mesh_route_cache_tokens_total", '{pool="prefill",kind="prompt"}')
            ],
            280,
        )
        self.assertEqual((engine.skipped, len(engine.times)), (2, 4))
        self.assertEqual(
            engine.increase[("atom:prefix_cache_full_tokens_total", "")], 280
        )
        self.assertEqual(
            engine.gauges[0][
                ("atom:scheduler_requests", '{dp_rank="0",state="waiting"}')
            ],
            2.0,
        )
        self.assertEqual(
            {name for gauge in engine.gauges for name, _ in gauge},
            {"atom:scheduler_requests"},
        )
        self.assertFalse(engine.reset)
        (run / "metrics/front.prom").write_text("mesh_route_branch_total 1\n")
        with self.assertRaises(rundir.RunError) as raised:
            rundir.read_metrics(run, config, T0 + 10, T0 + 110, wanted)
        self.assertIn("no '# scrape_ts_ms <unix ms>' line", str(raised.exception))

    def test_a_counter_that_went_down_is_a_restart(self):
        run = make_run(self.root)
        scrapes = (run / "metrics/router.prom").read_text().split("# scrape_ts_ms")
        scrapes[-2] = scrapes[-2].replace(" 1280\n", " 5\n")
        (run / "metrics/router.prom").write_text("# scrape_ts_ms".join(scrapes))
        router = rundir.read_metrics(run, {}, T0 + 10, T0 + 110, ())[1]
        self.assertTrue(router.reset)

    def test_requests_chains_and_the_route_log(self):
        run = make_run(self.root)
        requests = rundir.read_requests(run)
        self.assertEqual([r["request_id"] for r in requests], [r[0] for r in REQUESTS])
        chains = rundir.read_chains(run)
        self.assertEqual((chains.scheme, chains.block), ("test", 10))
        for request, _, _, _, chain, _ in reversed(REQUESTS):
            self.assertEqual(list(chains.chain(request)), chain)
        self.assertEqual(chains.rows["r5"][:2], ("r1", 6))
        chains.add("x", {"after": "r5", "keep": 2, "range": [40, 3]})
        self.assertEqual(list(chains.chain("x")), [1, 2, 40, 41, 42])
        chains.add("y", {"after": "x", "keep": 9, "append": [1]})
        chains.add("z", {"after": "gone", "keep": 1})
        for request, message in (
            ("y", "keeps 9 of 5 blocks"),
            ("z", "continues gone, which is unknown"),
        ):
            with self.assertRaises(rundir.RunError) as raised:
                chains.chain(request)
            self.assertIn(message, str(raised.exception))
        route = rundir.read_route_log(run)
        self.assertEqual(len(route), 12)
        self.assertEqual(
            route[4],
            {
                "ts": T0 + 30.0,
                "request_id": "r2",
                "pool": "prefill",
                "policy": "agentic",
                "branch": "hit",
                "unit": U1,
            },
        )
        self.assertEqual(
            (route[5]["pool"], route[5]["unit"]), ("decode", "http://d:1@0")
        )
        (run / "router/route.log").write_text(
            "2026-11-30T00:53:50.250000000Z 2026-11-30 00:53:50  INFO mesh::route: Selected worker "
            'pool="regular" policy="round_robin" branch="round_robin" worker="http://w:1" active_requests=0\n'
            '2026-11-30 00:53:51  INFO mesh::route: No worker selected pool="regular"\n'
        )
        self.assertEqual(
            rundir.read_route_log(run),
            [
                {
                    "ts": T0 + 30.25,
                    "request_id": None,
                    "pool": "regular",
                    "policy": "round_robin",
                    "branch": "round_robin",
                    "unit": "http://w:1",
                }
            ],
        )
        (run / "router/route.log").unlink()
        self.assertIsNone(rundir.read_route_log(run))
        (run / "bench/chains.jsonl.gz").unlink()
        self.assertIsNone(rundir.read_chains(run))
        (run / "bench/requests.jsonl").unlink()
        with self.assertRaises(rundir.RunError):
            rundir.read_requests(run)


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def test_the_levels_of_the_tiny_run(self):
        run = make_run(self.root)
        requests, chains = rundir.read_requests(run), rundir.read_chains(run)
        placement = {request: unit for request, _, _, _, _, unit in REQUESTS}
        for jobs in (1, 3):
            built, left_out = replay.levels(CONFIG, 10.0, placement)
            self.assertEqual(left_out, {})
            totals = replay.replay_in_processes(
                jobs,
                requests,
                chains,
                built,
                lambda r: (r["t_start_ms"] + r["ttft_ms"],) * 2,
                lambda r: r["request_id"] != "w1",
            )
            reused = {
                key: total["gpu"] + total["group"] + total["store"]
                for key, total in totals.items()
            }
            self.assertEqual(
                reused,
                {
                    "L0": 160.0,
                    "L0_at_start": 160.0,
                    "L1": 130.0,
                    "L2.longest_prefix": 130.0,
                    "L2.session_sticky": 130.0,
                    "rr": 70.0,
                    "L3": 80.0,
                },
            )
            self.assertEqual(
                {(t["n"], t["prompt"]) for t in totals.values()}, {(5, PROMPT)}
            )
        built, left_out = replay.levels(CONFIG, 10.0, "no router/route.log")
        self.assertEqual(
            (sorted(built), left_out),
            (
                [
                    "L0",
                    "L0_at_start",
                    "L1",
                    "L2.longest_prefix",
                    "L2.session_sticky",
                    "rr",
                ],
                {"L3": "no router/route.log"},
            ),
        )
        built, left_out = replay.levels(
            CONFIG, 10.0, placement | {"r1": "http://elsewhere:1"}
        )
        self.assertEqual(
            left_out,
            {
                "L3": "a request went to http://elsewhere:1, which is not one of config.md's units"
            },
        )
        built, left_out = replay.levels(
            {k: v for k, v in CONFIG.items() if k != "units"}, 10.0, placement
        )
        self.assertEqual(
            (list(built), set(left_out.values())),
            (["L0", "L0_at_start"], {"config.md has no units"}),
        )

    def test_what_a_request_would_have_reused_on_another_unit(self):
        run = make_run(self.root)
        requests, chains = rundir.read_requests(run), rundir.read_chains(run)
        placement = {request: unit for request, _, _, _, _, unit in REQUESTS}

        def totals(jobs, elsewhere):
            built, _ = replay.levels(CONFIG, 10.0, placement)
            return replay.replay_in_processes(
                jobs,
                requests,
                chains,
                built,
                lambda r: (r["t_start_ms"] + r["ttft_ms"],) * 2,
                lambda r: r["request_id"] != "w1",
                False,
                elsewhere,
            )

        plain = totals(1, None)
        self.assertNotIn("elsewhere", plain["L3"])
        asked = {"w1": U1, "r1": U0, "r2": U0, "r3": U0, "r4": "http://p:1@9", "r5": U1}
        for jobs in (1, 3):
            found = totals(jobs, {"L3": asked})
            # Its prompt tokens, those it reused on its own unit, those it would
            # have reused on the other: of the caches as the router's placements
            # left them when it was looked up. r1 is asked about its own unit;
            # w1 is not of the window, and r4's unit is no unit of the pool.
            self.assertEqual(
                found["L3"].pop("elsewhere"),
                {
                    "r1": (60, 40.0, 40.0),
                    "r2": (40, 0.0, 20.0),
                    "r3": (50, 40.0, 20.0),
                    "r5": (70, 0.0, 20.0),
                },
            )
            # Asking changes nothing of what the levels count.
            self.assertEqual(found, plain)
        self.assertNotIn("elsewhere", totals(1, {"L3": asked})["rr"])

    def test_the_other_unit_is_looked_at_before_the_request_takes_hold(self):
        # Two units over one lower tier. a's device tier holds 1 and 2, nobody's;
        # the lower tier holds 6 and 5.
        model = cache_model.CacheModel(
            {name: {"capacity": 2, "lower": "t"} for name in "ab"}, {"t": 4}
        )
        for request, chain in (("p", [5, 6]), ("q", [1, 2])):
            model.start(request, "a", chain)
            model.finish(request)
        chains = rundir.Chains()
        chains.add("r", {"keep": 0, "append": [5, 2, 7]}, {"scheme": "t", "block": 10})
        chains.settle()
        request = {"request_id": "r", "t_start_ms": 0, "prompt_tokens": 30}
        found = replay.replay(
            [request],
            chains,
            {"L3": (model, replay.recorded({"r": "a"}))},
            lambda r: (100, 100),
            lambda r: True,
            elsewhere={"L3": {"r": "b"}},
        )
        # On a the request loads block 5 from the lower tier, which pushes 2 out
        # of a's device tier into that tier. b sees 5 there, and 2 only once the
        # request is on a: before it, b would have reused one block.
        self.assertEqual(found["L3"]["store"], 10.0)
        self.assertEqual(found["L3"]["elsewhere"], {"r": (30, 10.0, 10.0)})
        self.assertEqual(model.lookup("b", [5, 2]), {"gpu": 0, "group": 0, "store": 2})

    def test_the_cache_geometry_of_a_config(self):
        config = {
            "units": "a, b",
            "kv_capacity_blocks": "a=10 b=20",
            "block_tokens": "32",
            "lower_tier_blocks": "100",
            "share_groups": "a+b",
        }
        shape = replay.geometry(config, 16.0)
        self.assertEqual(
            shape["units"],
            {
                "a": {"capacity": 20, "group": "g0", "lower": "a"},
                "b": {"capacity": 40, "group": "g0", "lower": "b"},
            },
        )
        self.assertEqual(shape["lower_tiers"], {"a": 200, "b": 200})
        self.assertEqual(
            replay.pooled(shape),
            {
                "units": {"pool": {"capacity": 60, "lower": "pool"}},
                "lower_tiers": {"pool": 400},
            },
        )
        shared = replay.geometry(config | {"lower_tier_blocks": "100 shared"}, 16.0)
        self.assertEqual(shared["lower_tiers"], {"pool": 200})
        self.assertEqual({u["lower"] for u in shared["units"].values()}, {"pool"})
        self.assertEqual(replay.pooled(shared)["lower_tiers"], {"pool": 200})
        free = replay.geometry(
            {"units": "a b", "kv_capacity_blocks": "unbounded", "block_tokens": "16"},
            16.0,
        )
        self.assertEqual(
            replay.pooled(free),
            {"units": {"pool": {"capacity": None}}, "lower_tiers": {}},
        )
        for change, message in (
            ({"kv_capacity_blocks": "a=10"}, "does not name every unit once"),
            ({"share_groups": "a+c"}, "share_groups names c"),
            ({"lower_tier_blocks": "100 each"}, "'<blocks>' or '<blocks> shared'"),
        ):
            with self.assertRaises(replay.LeftOut) as raised:
                replay.geometry(config | change, 16.0)
            self.assertIn(message, str(raised.exception))

    def test_the_last_block_goes_by_the_count_the_chain_was_hashed_from(self):
        """The same 60-token prompt twice; the client counts 65 tokens."""
        chains = rundir.Chains()
        chains.add(
            "a",
            {"keep": 0, "append": [1, 2, 3, 4, 5, 6]},
            {"scheme": "router", "block": 10},
        )
        chains.add("b", {"after": "a", "keep": 6, "append": []})
        requests = [
            {"request_id": name, "t_start_ms": at, "ttft_ms": 10.0, "prompt_tokens": 65}
            for name, at in (("a", 0), ("b", 1000))
        ]

        def reused() -> float:
            built, _ = replay.levels({}, 10, "no placement")
            totals = replay.replay(
                requests,
                chains,
                {"L0": built["L0"]},
                lambda r: (r["t_start_ms"] + 10.0, r["t_start_ms"] + 10.0),
                lambda r: True,
            )
            return totals["L0"]["gpu"]

        # By the client's 65 tokens the sixth block is not the last token's: b reuses all six.
        self.assertEqual(reused(), 60.0)
        # The router hashed 60 tokens: the sixth block holds the last one.
        chains.tokens = {"a": 60, "b": 60}
        self.assertEqual(reused(), 50.0)

    def test_an_answer_first_fills_the_block_the_prompt_left_partial(self):
        """Blocks of 16 tokens. A prompt of 20 tokens and an answer of 13 make 33
        tokens, two full blocks: the second is the prompt's tail and 12 tokens of
        the answer, and the session's next prompt reuses it."""
        chains = rundir.Chains()
        chains.add("a", {"keep": 0, "append": [1]}, {"scheme": "router", "block": 16})
        chains.add("b", {"after": "a", "keep": 1, "append": [2, 3]})
        requests = [
            {"request_id": "a", "session": "s", "t_start_ms": 0, "ttft_ms": 10.0}
            | {"prompt_tokens": 20, "output_tokens": 13},
            {"request_id": "b", "session": "s", "t_start_ms": 1000, "ttft_ms": 10.0}
            | {"prompt_tokens": 60, "output_tokens": 3},
        ]

        def reused(answer: int) -> float:
            requests[0]["output_tokens"] = answer
            built, _ = replay.levels({}, 16, "no placement")
            totals = replay.replay(
                requests,
                chains,
                {"L0": built["L0"]},
                lambda r: (r["t_start_ms"] + 10.0, r["t_start_ms"] + 500.0),
                lambda r: True,
                True,
            )
            return totals["L0"]["gpu"]

        self.assertEqual(reused(13), 32.0)  # 33 tokens: blocks 1 and 2
        self.assertEqual(reused(11), 16.0)  # 31 tokens: the second block is not full
        self.assertEqual(reused(12), 32.0)  # 32 tokens: exactly two blocks
        self.assertEqual(
            reused(28), 48.0
        )  # 48 tokens: three blocks, all of b's but its last

    def test_requests_take_their_turn_when_they_are_looked_up(self):
        """b is sent while a still computes the blocks they share, and is
        admitted after a's first token: an engine looks b up then, not when it
        was sent."""
        chains = rundir.Chains()
        chains.add(
            "a", {"keep": 0, "append": [1, 2, 3, 4, 5]}, {"scheme": "t", "block": 10}
        )
        chains.add("b", {"after": "a", "keep": 4, "append": [6, 7]})
        requests = [
            {"request_id": "a", "t_start_ms": 0, "prompt_tokens": 55},
            {"request_id": "b", "t_start_ms": 50, "prompt_tokens": 65},
        ]
        first_token = {"a": 100.0, "b": 450.0}

        def reused(admitted) -> dict:
            built, _ = replay.levels({}, 10, "no placement")

            def times(request):
                at = first_token[request["request_id"]]
                return (*admitted(request), at, at)

            totals = replay.replay(requests, chains, built, times, lambda r: True)
            return {key: total["gpu"] for key, total in totals.items()}

        # Looked up when sent, b finds nothing: a has no first token yet.
        self.assertEqual(reused(lambda r: ()), {"L0": 0.0, "L0_at_start": 40.0})
        # Admitted at 300 ms, it finds the four blocks. The level without times
        # goes by the order of sending either way.
        late = reused(lambda r: ({"a": 0.0, "b": 300.0}[r["request_id"]],))
        self.assertEqual(late, {"L0": 40.0, "L0_at_start": 40.0})
        # A request admitted before another that was sent earlier goes first:
        # b computes at 100 ms what a, sent before it, looks up at 300 ms.
        first_token.update(a=400.0, b=100.0)
        swapped = reused(lambda r: ({"a": 300.0, "b": 60.0}[r["request_id"]],))
        self.assertEqual(swapped["L0"], 40.0)
        self.assertEqual(
            swapped["L0_at_start"], 40.0
        )  # a sent first, b reuses its blocks

    def test_decode_output_joins_the_chain_of_a_regular_pool(self):
        chains = rundir.Chains()
        chains.add(
            "q1", {"keep": 0, "append": [1, 2, 3]}, {"scheme": "test", "block": 10}
        )
        chains.add("q2", {"after": "q1", "keep": 3, "append": [4, 5, 6]})
        requests = [
            {
                "request_id": "q1",
                "session": "s",
                "t_start_ms": 0,
                "e2e_ms": 50.0,
                "prompt_tokens": 30,
                "output_tokens": 25,
            },
            {
                "request_id": "q2",
                "session": "s",
                "t_start_ms": 100,
                "e2e_ms": 50.0,
                "prompt_tokens": 60,
                "output_tokens": 5,
            },
        ]
        for decode, reused in ((True, 50.0), (False, 30.0)):
            built = {
                "L0": (
                    cache_model.CacheModel({"pool": {}}),
                    lambda request, chain, model: "pool",
                )
            }
            totals = replay.replay(
                requests,
                chains,
                built,
                lambda r: (r["t_start_ms"], r["t_start_ms"] + r["e2e_ms"]),
                lambda r: r["request_id"] == "q2",
                decode,
            )
            self.assertEqual(
                totals["L0"],
                {"n": 1, "prompt": 60, "gpu": reused, "group": 0.0, "store": 0.0},
            )

    def test_blocks_enter_when_computed_and_the_last_block_never_counts(self):
        chains = rundir.Chains()
        hashed = {"scheme": "test", "block": 10}
        for request in "abc":
            chains.add(request, {"keep": 0, "append": [1, 2, 3, 4]}, hashed)

        def one(name, start, ttft, e2e):
            return {
                "request_id": name,
                "t_start_ms": start,
                "ttft_ms": ttft,
                "e2e_ms": e2e,
                "prompt_tokens": 40,
            }

        def reused(requests, times):
            built = {
                key: (cache_model.CacheModel({"pool": {}}), lambda *_: "pool")
                for key in ("L0", "L0_at_start")
            }
            totals = replay.replay(requests, chains, built, times, lambda r: True)
            return {key: total["gpu"] for key, total in totals.items()}

        def prefill(r):
            return (r["t_start_ms"] + r["ttft_ms"],) * 2

        def regular(r):
            return r["t_start_ms"] + r["ttft_ms"], r["t_start_ms"] + r["e2e_ms"]

        # b starts while a still computes the same prompt; c comes after both.
        overlap = [
            one("a", 0, 1000, 1000),
            one("b", 500, 1000, 1000),
            one("c", 5000, 100, 100),
        ]
        # Of four blocks three can count: the fourth holds the last token.
        self.assertEqual(reused(overlap, prefill), {"L0": 30.0, "L0_at_start": 60.0})
        # A unit that also decodes has the blocks from the first token on, not from the end.
        early = [one("a", 0, 100, 1000), one("b", 500, 100, 1000)]
        self.assertEqual(reused(early, regular)["L0"], 30.0)
        # Without times the whole chain is in at the start, its last block too:
        # a longer prompt that starts meanwhile reuses all four blocks.
        chains.add("e", {"keep": 0, "append": [1, 2, 3, 4, 5, 6]}, hashed)
        longer = [
            one("a", 0, 1000, 1000),
            {**one("e", 500, 1000, 1000), "prompt_tokens": 60},
        ]
        self.assertEqual(reused(longer, prefill), {"L0": 0.0, "L0_at_start": 40.0})
        # A prompt that ends inside a block: the full blocks before it all count.
        chains.add("d", {"keep": 0, "append": [1, 2, 3, 4]}, hashed)
        partial = [
            one("a", 0, 100, 100),
            {**one("d", 500, 100, 100), "prompt_tokens": 45},
        ]
        self.assertEqual(reused(partial, prefill)["L0"], 40.0)


if __name__ == "__main__":
    unittest.main()
