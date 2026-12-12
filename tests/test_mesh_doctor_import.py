# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`doctor import`, `chains` and `scrapes`: building a run directory."""

import contextlib
import gzip
import io
import json
import random
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / ".github/scripts/atomesh/observability"
sys.path[:0] = [str(SCRIPTS), str(Path(__file__).resolve().parent)]

from doctor import cache_model, cli, importer, rundir, scorecard
from mesh_doctor_run import PROMPT, REQUESTS, T0, make_run


def aiperf_record(
    request, at, session, parent, chain, phase="profiling", failed=False
) -> dict:
    meta = {
        "x_request_id": request,
        "x_correlation_id": session,
        "turn_index": 0,
        "request_start_ns": (T0 + at) * 10**9 + 123_456,
        "benchmark_phase": phase,
        "source_trace_id": "trace",
        "source_outer_idx": at,
        "root_correlation_id": parent or session,
    }
    if parent:
        meta["parent_correlation_id"] = parent
    if failed:
        return {
            "metadata": meta,
            "metrics": ["error_isl"],
            "error": {"type": "Timeout"},
        }
    metrics = {
        "time_to_first_token": {"value": 500.0, "unit": "ms"},
        "request_latency": {"value": 2500.0, "unit": "ms"},
        "usage_prompt_tokens": {"value": 10 * len(chain), "unit": "tokens"},
        "input_sequence_length": {"value": 10 * len(chain) + 1, "unit": "tokens"},
        "usage_prompt_cache_read_tokens": {
            "value": 10 * len(chain) - 20,
            "unit": "tokens",
        },
        "output_sequence_length": {"value": 5, "unit": "tokens"},
    }
    return {"metadata": meta, "metrics": metrics}


def delivered(root: Path) -> Path:
    """What a run's owner hands over: scrapes, the client's output, free text."""
    source = make_run(root / "made")
    out = root / "delivered" / "run_tiny_agentic"
    (out / "metrics").mkdir(parents=True)
    (out / "bench").mkdir()
    with gzip.open(out / "metrics/router.prom.gz", "wt") as handle:
        handle.write((source / "metrics/router.prom").read_text())
    (source / "metrics/prefill-0.prom.gz").rename(out / "metrics/p0.prom.gz")
    (out / "config.md").write_text("# tiny\n\n2 prefill ranks, 6 KV blocks each.\n")
    with (out / "bench/profile_export.jsonl").open("w") as handle:
        for request, at, session, parent, chain, _ in REQUESTS:
            phase = "warmup" if request == "w1" else "profiling"
            handle.write(
                json.dumps(aiperf_record(request, at, session, parent, chain, phase))
                + "\n"
            )
    return out


def brute_force_hits(rows: list, traces: dict) -> list[int]:
    """Blocks each request finds already sent, by the rule of the message
    layout: with its own session as far as the hash ids agree, with another
    session of its tree only inside both first messages."""

    def common(a, b):
        return next(
            (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))
        )

    own, tree, first, hits = {}, {}, {}, []
    for row in rows:
        ref, session = row["aiperf"], row["session"]
        top = traces[ref["trace"]]
        ids = top[ref["outer"]]
        ids = (ids["requests"][ref["inner"]] if ref.get("inner") is not None else ids)[
            "hash_ids"
        ]
        if session not in first:
            first[session] = ids
            if row["turn"]:
                if ref.get("inner") is not None:
                    earlier = top[ref["outer"]]["requests"][: ref["inner"]]
                else:
                    earlier = [e for e in top[: ref["outer"]] if "requests" not in e]
                alike = [e["hash_ids"] for e in earlier if e["hash_ids"][0] == ids[0]]
                first[session] = alike[0] if alike else ids
        inside = common(first[session], ids)
        mine = max((common(ids, sent) for sent in own.get(session, ())), default=0)
        others = max(
            (
                min(common(ids, sent), inside, theirs)
                for sent, theirs in tree.get(ref["root"], ())
            ),
            default=0,
        )
        hits.append(max(mine, others))
        own.setdefault(session, []).append(ids)
        tree.setdefault(ref["root"], []).append((ids, inside))
    return hits


def random_traces(rng) -> tuple[list, dict]:
    """Two traces: a main session, forks carved out of its list, and subagents."""
    rows, traces = [], {}
    for trace in ("t0", "t1"):
        top, context, serial = [], [rng.randint(1, 3)], 0
        sessions = {"main": 0}
        for outer in range(rng.randint(6, 14)):
            if rng.random() < 0.25:
                inner = []
                sub = [rng.randint(1, 3)] + [
                    rng.randint(1, 5) for _ in range(rng.randint(0, 3))
                ]
                for _ in range(rng.randint(1, 4)):
                    sub = sub[: rng.randint(1, len(sub))] + [
                        rng.randint(1, 5) for _ in range(rng.randint(1, 3))
                    ]
                    inner.append({"hash_ids": list(sub)})
                top.append({"requests": inner})
                skip = rng.randint(0, len(inner) - 1)
                for index in range(skip, len(inner)):
                    rows.append(
                        (trace, outer, index, f"{trace}-sub{outer}", index, "main")
                    )
                continue
            context = context[: rng.randint(1, len(context))] + [
                rng.randint(1, 5) for _ in range(rng.randint(1, 4))
            ]
            top.append({"hash_ids": list(context)})
            session = rng.choice(["main", "main", "fork-a", "fork-b"])
            turn = sessions.get(session, rng.randint(0, 2))
            sessions[session] = turn + 1
            rows.append(
                (
                    trace,
                    outer,
                    None,
                    f"{trace}-{session}",
                    turn,
                    None if session == "main" else "main",
                )
            )
            serial += 1
        traces[trace] = top
    rng.shuffle(rows)
    rows.sort(key=lambda row: (row[3], row[4]))  # a session's turns stay in order
    rng.shuffle(order := sorted({row[3] for row in rows}))
    mixed, by_session = [], {s: [r for r in rows if r[3] == s] for s in order}
    while any(by_session.values()):
        session = rng.choice([s for s in order if by_session[s]])
        mixed.append(by_session[session].pop(0))
    return [
        {
            "request_id": f"q{index}",
            "session": session,
            "turn": turn,
            "aiperf": {
                "trace": trace,
                "outer": outer,
                "inner": inner,
                "root": f"{trace}-main",
            },
        }
        | ({"parent_session": f"{trace}-{parent}"} if parent else {})
        for index, (trace, outer, inner, session, turn, parent) in enumerate(mixed)
    ], traces


class ImportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def test_aiperf_records_become_request_rows(self):
        path = self.root / "profile_export.jsonl"
        records = [
            aiperf_record("a", 3, "s", "p", [1, 2, 3], "warmup"),
            aiperf_record("b", 4, "s", None, [1], failed=True),
        ]
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
        first, second = importer.aiperf_requests(path)
        self.assertEqual(
            first,
            {
                "request_id": "a",
                "session": "s",
                "turn": 0,
                "parent_session": "p",
                "t_start_ms": (T0 + 3) * 1000,
                "ttft_ms": 500.0,
                "e2e_ms": 2500.0,
                "prompt_tokens": 30,
                "cached_tokens": 10,
                "output_tokens": 5,
                "status": 200,
                "aiperf": {
                    "phase": "warmup",
                    "trace": "trace",
                    "outer": 3,
                    "root": "p",
                },
            },
        )
        self.assertEqual(second["status"], 0)
        self.assertEqual(second["aiperf"]["root"], "s")
        for absent in (
            "ttft_ms",
            "e2e_ms",
            "prompt_tokens",
            "cached_tokens",
            "parent_session",
        ):
            self.assertNotIn(absent, second)

    def test_vllm_bench_results_are_anchored_at_the_bench_end(self):
        path = self.root / "result.json"
        result = {
            "start_times": [100.0, 101.0],
            "latencies": [2.0, 3.0],
            "ttfts": [0.5, 0.25],
            "input_lens": [10, 20],
            "output_lens": [3, 4],
            "errors": ["", "boom"],
        }
        path.write_text(json.dumps(result))
        rows = list(importer.vllm_bench_requests(path, 1000.0))
        self.assertEqual(
            rows[0],
            {
                "t_start_ms": 996_000,
                "prompt_tokens": 10,
                "output_tokens": 3,
                "status": 200,
                "ttft_ms": 500.0,
                "e2e_ms": 2000.0,
            },
        )
        self.assertEqual(
            rows[1],
            {
                "t_start_ms": 997_000,
                "prompt_tokens": 20,
                "output_tokens": 4,
                "status": 0,
            },
        )

    def test_import_writes_the_run_block_from_the_scrapes_and_the_client_output(self):
        source, out = delivered(self.root), self.root / "run_tiny_agentic"
        before = sorted(p.name for p in source.rglob("*"))
        given = {"block_tokens": "10", "bench_end_utc": str(T0 + 110)}
        missing = importer.import_run(source, out, None, given)
        self.assertEqual(missing, [])
        self.assertEqual(sorted(p.name for p in source.rglob("*")), before)
        config = rundir.read_config(out)
        expected = {
            "scene": "tiny",
            "policy": "agentic",
            "backend": "atom",
            "model": "m",
            "bench_start_utc": "2026-11-30T00:53:21.000Z",
            "bench_end_utc": str(T0 + 110),
            "units": "http://p:1@0 http://p:1@1",
            "targets": "p0=prefill",
            "kv_capacity_blocks": "6",
            "block_tokens": "10",
        }
        self.assertEqual({k: config[k] for k in expected}, expected)
        self.assertEqual(config["warmup_s"], 19.0)
        self.assertIn(
            "2 prefill ranks, 6 KV blocks each.", (out / "config.md").read_text()
        )
        self.assertTrue((out / "metrics/p0.prom.gz").is_symlink())
        card = scorecard.analyze(out)
        self.assertEqual(card["window"]["requests"]["value"], 5)
        self.assertAlmostEqual(card["cache"]["L5"]["value"], 80 / PROMPT)
        self.assertAlmostEqual(card["controllable_share"]["value"], 0.6)
        self.assertIn(
            "cache.L0: no block chains of the requests: neither decision records with blocks, which is "
            "where the requests of a chat run get theirs, nor bench/chains.jsonl",
            card["validity"]["reasons"],
        )

    def test_the_capacity_of_a_vllm_engine_is_its_block_pool(self):
        source = self.root / "run_x_dp_sticky"
        (source / "metrics").mkdir(parents=True)
        info = (
            'vllm:cache_config_info{block_size="128",kv_cache_size_tokens="30839413",'
            'num_gpu_blocks="362017"} 1.0\n'
            'vllm:simple_kv_offload_info{backend="cpu",capacity_blocks="804859"} 1.0\n'
            "# TYPE vllm:prompt_tokens_total counter\nvllm:prompt_tokens_total 5\n"
        )
        scrapes = "".join(f"# scrape_ts_ms {(T0 + at) * 1000}\n{info}" for at in (1, 3))
        (source / "metrics/rank0.prom").write_text(scrapes)
        keys = importer.inferred(source, source.name, [])
        self.assertEqual(
            keys,
            {
                "scene": "x",
                "policy": "dp_sticky",
                "backend": "vllm",
                "targets": "rank0=regular",
                "lower_tier_blocks": "804859",
                "kv_capacity_blocks": "362017",
                "block_tokens": "128",
            },
        )

    def test_import_asks_for_what_nothing_says(self):
        source = delivered(self.root)
        (source / "metrics/router.prom.gz").unlink()
        renamed = source.with_name("c512")
        source.rename(renamed)
        errors, printed = io.StringIO(), io.StringIO()
        with contextlib.redirect_stderr(errors), contextlib.redirect_stdout(printed):
            code = cli.main(
                [
                    "import",
                    str(renamed),
                    "--out",
                    str(self.root / "out"),
                    "--set",
                    "policy=agentic",
                ]
            )
        self.assertEqual(code, 2)
        self.assertIn(
            "the run block lacks scene, model: pass --set <key>=<value>",
            errors.getvalue(),
        )
        self.assertIn("policy: agentic", printed.getvalue())
        with contextlib.redirect_stderr(errors), contextlib.redirect_stdout(printed):
            code = cli.main(
                ["import", str(self.root), "--out", str(self.root / "out2")]
            )
        self.assertEqual(code, 2)
        self.assertIn("no per-request client output", errors.getvalue())

    def test_a_pair_without_its_equals_sign_is_a_usage_error(self):
        source = delivered(self.root)
        for arguments, said in (
            (
                ["import", str(source), "--out", str(self.root / "o"), "--set", "x"],
                "--set x: expected <key>=<value>",
            ),
            (
                ["scrapes", str(self.root / "e.json"), "--out", str(self.root / "m")]
                + ["--name", "http://h:1"],
                "--name http://h:1: expected <endpoint URL>=<file name>",
            ),
        ):
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors):
                self.assertEqual(cli.main(arguments), 2)
            self.assertIn(said, errors.getvalue())

    def test_chains_without_pyarrow_says_what_is_missing(self):
        run = make_run(self.root / "made")
        errors = io.StringIO()
        # None in sys.modules makes `import pyarrow` fail, as where it is not installed.
        absent = unittest.mock.patch.dict(sys.modules, {"pyarrow": None})
        with absent, contextlib.redirect_stderr(errors):
            code = cli.main(["chains", str(run), "--dataset", str(self.root)])
        self.assertEqual(code, 2)
        self.assertIn(
            "doctor chains: reading the dataset needs pyarrow", errors.getvalue()
        )

    def test_chains_share_blocks_as_the_message_layout_allows(self):
        rng = random.Random(1211)
        shared_across_sessions = 0
        for _ in range(60):
            rows, traces = random_traces(rng)
            chains = rundir.Chains()
            for row in importer.agentx_chains(rows, traces):
                if "request_id" in row:
                    chains.add(row["request_id"], row["blocks"])
                else:
                    self.assertEqual(row, {"hash": {"scheme": "agentx-trace"}})
            model = cache_model.CacheModel({"all": {}})
            expected = brute_force_hits(rows, traces)
            for row, hit in zip(rows, expected):
                chain = chains.chain(row["request_id"])
                entry = traces[row["aiperf"]["trace"]][row["aiperf"]["outer"]]
                if row["aiperf"]["inner"] is not None:
                    entry = entry["requests"][row["aiperf"]["inner"]]
                self.assertEqual(len(chain), len(entry["hash_ids"]))
                self.assertEqual(
                    model.start(row["request_id"], "all", chain)["gpu"], hit, row
                )
                shared_across_sessions += hit > 0 and row["turn"] == 0
        self.assertGreater(shared_across_sessions, 30)

    def test_scrapes_from_the_aiperf_export_carry_running_totals(self):
        def slices(values, key):
            return [
                {"start_ns": (T0 + i) * 10**9, "end_ns": (T0 + i + 1) * 10**9, key: v}
                for i, v in enumerate(values)
            ]

        buckets = [
            {"0.5": 1, "+Inf": 2},
            {"0.5": 0, "+Inf": 1},
            {"0.5": 2, "+Inf": 2},
            {"0.5": 0, "+Inf": 0},
        ]
        waits = [
            dict(s, count=b["+Inf"], sum=0.5 * b["+Inf"], buckets=b)
            for s, b in zip(slices([0] * 4, "x"), buckets)
        ]
        url = "http://10.0.0.1:20300/metrics"
        export = {
            "warmup_metrics": {
                "vllm:prefix_cache_hits": {
                    "type": "counter",
                    "series": [
                        {"endpoint_url": url, "timeslices": slices([7], "total")}
                    ],
                },
            },
            "metrics": {
                "vllm:prefix_cache_hits": {
                    "type": "counter",
                    "series": [
                        {
                            "endpoint_url": url,
                            "timeslices": slices([0, 10, 20, 30], "total")[1:],
                        }
                    ],
                },
                "vllm:num_requests_waiting": {
                    "type": "gauge",
                    "series": [
                        {
                            "endpoint_url": url,
                            "labels": {"engine": "0"},
                            "timeslices": slices([4, 5, 6, 8], "avg"),
                        }
                    ],
                },
                "vllm:request_queue_time_seconds": {
                    "type": "histogram",
                    "series": [{"endpoint_url": url, "timeslices": waits}],
                },
                "vllm:not_read_by_doctor": {
                    "type": "counter",
                    "series": [
                        {"endpoint_url": url, "timeslices": slices([1], "total")}
                    ],
                },
                "mesh_route_branch": {
                    "type": "counter",
                    "series": [
                        {
                            "endpoint_url": "http://10.0.0.1:20000/metrics",
                            "labels": {"pool": "prefill", "branch": 'a"b'},
                            "timeslices": slices([1, 1, 1, 1], "total"),
                        }
                    ],
                },
            },
        }
        path = self.root / "server_metrics_export.json"
        path.write_text(json.dumps(export))
        written = importer.aiperf_scrapes(
            path, self.root / "metrics", {url: "prefill-0"}, step=2.0
        )
        self.assertEqual(written, ["10_0_0_1_20000", "prefill-0"])
        config = {"targets": "10_0_0_1_20000=router"}
        targets = rundir.read_metrics(
            self.root, config, 0.0, float("inf"), ("vllm:num_requests_waiting",)
        )
        router, engine = targets
        self.assertEqual(router.role, "router")
        self.assertEqual(engine.times, [T0 + 2.0, T0 + 4.0])
        # Between the scrapes at 2 s and 4 s the counter grew by 20 + 30 and the histogram by 2 samples.
        self.assertEqual(engine.increase[("vllm:prefix_cache_hits_total", "")], 50.0)
        self.assertEqual(
            engine.increase[("vllm:request_queue_time_seconds_count", "")], 2.0
        )
        self.assertEqual(
            engine.increase[("vllm:request_queue_time_seconds_bucket", '{le="0.5"}')],
            2.0,
        )
        self.assertEqual(
            engine.increase[("vllm:request_queue_time_seconds_sum", "")], 1.0
        )
        self.assertEqual([list(g.values()) for g in engine.gauges], [[5.0], [8.0]])
        self.assertNotIn(("vllm:not_read_by_doctor_total", ""), engine.increase)
        self.assertEqual(
            router.increase[
                ("mesh_route_branch_total", '{branch="a\\"b",pool="prefill"}')
            ],
            2.0,
        )


if __name__ == "__main__":
    unittest.main()
