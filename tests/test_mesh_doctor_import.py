# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`doctor import`, `chains` and `scrapes`: building a run directory."""

import contextlib
import gzip
import io
import json
import random
import shutil
import subprocess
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

    def said(self, *arguments) -> str:
        """The one line a command that ends with exit status 2 leaves on
        standard error."""
        errors = io.StringIO()
        with (
            contextlib.redirect_stderr(errors),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            code = cli.main([str(argument) for argument in arguments])
        self.assertEqual(code, 2, errors.getvalue())
        lines = errors.getvalue().splitlines()
        self.assertEqual(len(lines), 1, lines)
        return lines[0]

    def test_an_export_that_cannot_be_read_is_named(self):
        export, out = self.root / "server_metrics_export.json", self.root / "metrics"
        self.assertRegex(
            self.said("scrapes", export, "--out", out),
            rf"^doctor scrapes: {export}: cannot be read after line 0 \(.*No such file",
        )
        export.write_text('{"metrics": {"vllm:num_requests_waiting": {"type": "gau')
        self.assertRegex(
            self.said("scrapes", export, "--out", out),
            rf"^doctor scrapes: {export}: not JSON \(",
        )
        export.write_text("[1, 2]")
        self.assertEqual(
            self.said("scrapes", export, "--out", out),
            f"doctor scrapes: {export}: not a server metrics export: no JSON object",
        )
        # A compressed export that ends early is not what it held up to there.
        packed = self.root / "server_metrics_export.json.gz"
        whole = gzip.compress(json.dumps({"metrics": {}}).encode())
        packed.write_bytes(whole[: len(whole) // 2])
        self.assertRegex(
            self.said("scrapes", packed, "--out", out),
            rf"^doctor scrapes: {packed}: cut after line 0 \(",
        )
        # Nothing was written for an export that could not be read.
        self.assertFalse(out.exists())

    def test_a_client_output_that_cannot_be_read_is_named(self):
        source = delivered(self.root)
        client = source / "bench/profile_export.jsonl"
        whole = client.read_text()
        self.assertEqual(whole.count("\n"), 6)
        # The line the client was writing when it stopped is the seventh.
        client.write_text(whole + '{"metadata": {"x_request_id": "r6", "requ')
        self.assertRegex(
            self.said("import", source, "--out", self.root / "one"),
            rf"^doctor import: {client}:7: not JSON \(",
        )
        # A compressed output that ends early.
        client.unlink()
        packed = source / "bench/profile_export.jsonl.gz"
        data = gzip.compress(whole.encode() * 50)
        packed.write_bytes(data[: len(data) // 2])
        self.assertRegex(
            self.said("import", source, "--out", self.root / "two"),
            rf"^doctor import: {packed}: cut after line \d+ \(",
        )
        # Rows as `analyze` reads them, one of them not JSON.
        packed.unlink()
        rows = source / "bench/requests.jsonl"
        rows.write_text('{"t_start_ms": 1}\n\n{"t_start_ms": 2,\n')
        self.assertRegex(
            self.said("import", source, "--out", self.root / "three"),
            rf"^doctor import: {rows}:3: not JSON \(",
        )
        # The result of `vllm bench serve`, which is one JSON value.
        rows.unlink()
        result = source / "bench/result.json"
        result.write_text('{"start_times": [100.0, 101.0], "latencies"')
        self.assertRegex(
            self.said(
                "import",
                source,
                "--out",
                self.root / "four",
                "--set",
                f"bench_end_utc={T0 + 110}",
            ),
            rf"^doctor import: {result}: not JSON \(",
        )

    @unittest.skipUnless(shutil.which("zstd"), "needs the zstd command")
    def test_a_zstd_file_that_cannot_be_read_to_its_end_is_not_a_shorter_one(self):
        rows = [{"t_start_ms": 1000 * index, "pad": "x" * 64} for index in range(4000)]
        plain = self.root / "requests.jsonl"
        plain.write_text("".join(json.dumps(row) + "\n" for row in rows))
        packed = self.root / "requests.jsonl.zst"
        subprocess.run(["zstd", "-q", str(plain), "-o", str(packed)], check=True)
        self.assertEqual(len(list(importer.lines_of(packed))), 4000)
        # Cut at half: the lines zstd gets out before it fails are not the file.
        data = packed.read_bytes()
        packed.write_bytes(data[: len(data) // 2])
        ended = (
            rf"^{packed}: cannot be read to its end \(zstd -dc ended with status \d+\)$"
        )
        with self.assertRaisesRegex(rundir.RunError, ended):
            list(importer.lines_of(packed))
        # Not zstd at all: zstd puts out nothing and fails.
        packed.write_text(plain.read_text())
        with self.assertRaisesRegex(rundir.RunError, ended):
            list(importer.lines_of(packed))
        # Through the command it is one line on standard error, zstd's own
        # words not among them, and exit status 2.
        done = subprocess.run(
            [sys.executable, "-B", str(SCRIPTS / "doctor"), "scrapes", str(packed)]
            + ["--out", str(self.root / "metrics")],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(done.returncode, 2)
        self.assertEqual(len(done.stderr.splitlines()), 1, done.stderr)
        self.assertRegex(done.stderr, rf"^doctor scrapes: {packed}: cannot be read to")
        # And a file that is not there.
        packed.unlink()
        self.assertEqual(
            self.said("scrapes", packed, "--out", self.root / "metrics"),
            f"doctor scrapes: {packed} is missing",
        )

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


# Two vLLM rank servers as aiperf samples them, three times a second. On A
# four requests wait and one runs at every sample. On B none waits, and one
# runs at the first sample of a second and none at the other two.
SERVER_A, SERVER_B = "http://10.0.0.1:20300/metrics", "http://10.0.0.1:20301/metrics"
SAMPLES = {
    SERVER_A: {
        "vllm:num_requests_waiting": (4, 4, 4),
        "vllm:num_requests_running": (1, 1, 1),
    },
    SERVER_B: {
        "vllm:num_requests_waiting": (0, 0, 0),
        "vllm:num_requests_running": (1, 0, 0),
        # A gauge that is no count of requests: its mean is all that is kept.
        "vllm:cache_config_info": (1, 1, 1),
    },
}


class SliceTest(unittest.TestCase):
    """A gauge of `doctor scrapes` is the mean of a slice of the export, not
    an instant: what it says of a unit that was empty for a part of it."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def scraped(self, name: str, ranged: bool) -> Path:
        """The tiny run with the two rank servers' scrapes, made from an
        export of one-second slices over the bench; `ranged` slices have
        their lowest and highest sample, as aiperf writes them."""
        metrics = {}
        for url, gauges in SAMPLES.items():
            for gauge, samples in gauges.items():
                piece = {"avg": sum(samples) / len(samples)}
                if ranged:
                    piece |= {"min": min(samples), "max": max(samples)}
                slices = [
                    {"start_ns": (T0 + at) * 10**9, "end_ns": (T0 + at + 1) * 10**9}
                    | piece
                    for at in range(110)
                ]
                series = {"endpoint_url": url, "labels": {"engine": "0"}}
                metrics.setdefault(gauge, {"type": "gauge", "series": []})[
                    "series"
                ].append(series | {"timeslices": slices})
        run = make_run(self.root / name, backend="vllm", engine=False)
        export = self.root / name / "server_metrics_export.json"
        export.write_text(json.dumps({"metrics": metrics}))
        names = {SERVER_A: "prefill-0", SERVER_B: "prefill-1"}
        written = importer.aiperf_scrapes(export, run / "metrics", names, step=2.0)
        self.assertEqual(written, ["prefill-0", "prefill-1"])
        return run

    def gauges_of(self, run: Path, name: str) -> list:
        with gzip.open(run / f"metrics/{name}.prom.gz", "rt") as handle:
            scrape = handle.read().split("# scrape_ts_ms ")[1]
        return [line for line in scrape.splitlines() if line.startswith("vllm:")]

    def test_a_scrape_holds_the_mean_of_a_slice_and_its_lowest_and_highest_sample(self):
        run = self.scraped("ranged", True)
        self.assertEqual(
            self.gauges_of(run, "prefill-1"),
            [
                'vllm:cache_config_info{engine="0"} 1.0',
                'vllm:num_requests_running{engine="0"} 0.3333333333333333',
                'vllm:num_requests_running:slice_min{engine="0"} 0',
                'vllm:num_requests_running:slice_max{engine="0"} 1',
                'vllm:num_requests_waiting{engine="0"} 0.0',
                'vllm:num_requests_waiting:slice_min{engine="0"} 0',
                'vllm:num_requests_waiting:slice_max{engine="0"} 0',
            ],
        )
        # A slice without them, as an export of means alone, is written as before.
        self.assertEqual(
            self.gauges_of(self.scraped("means", False), "prefill-1"),
            [
                'vllm:cache_config_info{engine="0"} 1.0',
                'vllm:num_requests_running{engine="0"} 0.3333333333333333',
                'vllm:num_requests_waiting{engine="0"} 0.0',
            ],
        )

    def test_a_unit_empty_for_a_part_of_a_slice_may_have_taken_the_waiting_requests(
        self,
    ):
        """By the samples B is empty at two instants of three: 4 x 2 / 3 of
        the waiting 4 could have been spared at most (2 / 3), one request
        for the one empty unit at least (1 / 6). The slices say less: B's
        running requests average a third, between 0 and 1."""
        card = scorecard.analyze(self.scraped("ranged", True), ladder=False)
        load = card["load"]
        # A scrape every 2 s from 10 s to 110 s of the bench: 51, 4 waiting at each.
        found = {
            key: (load[key]["value"], load[key]["n"])
            for key in (
                "queued",
                "idle_while_waiting",
                "empty_while_waiting",
                "misplaced_wait",
                "misplaced_wait_bound",
            )
        }
        self.assertEqual(
            found,
            {
                "queued": (1.0, 51),
                "idle_while_waiting": (1.0, 51),
                # B was not empty through any slice: nothing is lost for certain.
                "empty_while_waiting": (0.0, 51),
                "misplaced_wait": (0.0, 204),
                # It may have been empty at an instant of every slice.
                "misplaced_wait_bound": (1.0, 204),
            },
        )
        for key in ("misplaced_wait", "misplaced_wait_bound"):
            self.assertIn("a mean of a slice counts by", load[key]["source"])
        # The text form gives the two as the ends they are.
        self.assertIn(
            "   misplaced wait 0.0% to 100.0%\n", scorecard.render(card, "ranged")
        )

    def test_scrape_files_of_means_alone_give_an_estimate_and_no_upper_figure(self):
        card = scorecard.analyze(self.scraped("means", False), ladder=False)
        load = card["load"]
        # No unit was empty through a slice; whether one was for a part of it,
        # a mean of a third does not say.
        self.assertEqual(
            (load["misplaced_wait"]["value"], load["misplaced_wait"]["n"]), (0.0, 204)
        )
        self.assertIn("an estimate from means", load["misplaced_wait"]["source"])
        self.assertNotIn("misplaced_wait_bound", load)
        # One figure is no lower end of two: the text form says what it is.
        said = scorecard.render(card, "means")
        self.assertIn(
            "   misplaced wait 0.0%, an estimate from means with no upper figure\n",
            said,
        )
        self.assertNotIn("misplaced wait 0.0% to", said)
        self.assertEqual(
            [
                reason
                for reason in card["validity"]["reasons"]
                if reason.startswith("load.misplaced_wait")
            ],
            [
                (
                    "load.misplaced_wait_bound: the scrapes of prefill-1 hold the waiting "
                    "and the running requests as means of a scrape interval without its "
                    "lowest and highest sample (files of an earlier `doctor scrapes`): "
                    "whether a unit was empty for a part of an interval is not known. "
                    "load.misplaced_wait counts the units that were empty through a whole "
                    "interval and is an estimate, not what a placement loses for certain; "
                    "write the scrape files again with `doctor scrapes` for both figures"
                )
            ],
        )


if __name__ == "__main__":
    unittest.main()
