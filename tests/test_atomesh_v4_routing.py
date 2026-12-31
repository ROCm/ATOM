# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Verify V4 DPA routing from the real catalog through the shell command builder."""

import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / ".github/scripts/atomesh"


def nightly_cell(env, model, case):
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "matrix.json"
        subprocess.run(
            [
                sys.executable,
                str(SCRIPTS / "pd_matrix.py"),
                "--suite=nightly",
                f"--model={model}",
                f"--case={case}",
                f"--output={output}",
            ],
            cwd=ROOT,
            env=env,
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        (cell,) = json.loads(output.read_text())["include"]
        return cell


def submit_exports(cell, env):
    """Run pd_submit.sh's export block on a cell and return what it exports."""
    source = (SCRIPTS / "pd_submit.sh").read_text()
    marker = "python3 - <<'PY'\n"
    start = source.index(marker) + len(marker)
    result = subprocess.run(
        [sys.executable, "-c", source[start : source.index("\nPY\n", start)]],
        env=dict(env, CELL_JSON=json.dumps(cell)),
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    exports = {}
    for line in result.stdout.splitlines():
        if line.startswith("export "):
            key, _, value = shlex.split(line)[1].partition("=")
            exports[key] = value
    return exports


class V4RoutingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = dict(
            os.environ,
            ATOMESH_SLURM_SUBMIT_RUNNER="atomesh-cicd",
            ATOMESH_SLURM_ACCOUNT="",
            ATOMESH_SLURM_PARTITION="",
            ATOMESH_MODEL_ROOT="/models",
            ATOMESH_LOG_ROOT="/logs",
            ATOMESH_NODE_POOL="pit2-p03-g13,pit2-p03-g27",
            ATOMESH_1P1D_NODES="",
            ATOMESH_2P1D_NODES="",
            ATOMESH_PD_RANK_MAPPING_POLICY="none",
        )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "matrix.json"
            subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "pd_matrix.py"),
                    "--suite",
                    "weekly",
                    "--model",
                    "DeepSeek-V4-Pro-0813",
                    "--output",
                    str(output),
                ],
                cwd=ROOT,
                env=cls.env,
                check=True,
                capture_output=True,
                text=True,
                timeout=30,
            )
            cls.cells = json.loads(output.read_text())["include"]
        cls.dpa_2p1d = nightly_cell(
            cls.env, "MiniMax-M3-MXFP4", "minimax-m3-fp4-2p1d-dpa-tp4"
        )
        cls.agentic_2p1d = nightly_cell(
            cls.env,
            "Kimi-K3-MXFP4",
            "kimi-k3-mxfp4-2p1d-tp8-dcp8-agentic-lmcache-1m-c72",
        )
        source = (SCRIPTS / "pd_server_atom.sh").read_text()
        functions = []
        for name in (
            "has_cli_flag",
            "is_agentic_dpa",
            "is_agentic_multi_prefill",
            "start_router",
        ):
            start = source.index(f"{name}() {{")
            functions.append(source[start : source.index("\n}\n", start) + 3])
        cls.script = "\n".join(functions) + """
dump_launch_info() { :; }
start_logged_process() { shift 2; printf 'ARG:%s\\n' "$@"; }
prefill_args=(--prefill http://prefill:8010)
decode_args=(--decode http://decode:8020)
start_router
"""

    def router_args(
        self, cell, policy=None, kind=None, role_policies=True, rank_mapping="none"
    ):
        exports = submit_exports(cell, self.env)
        # Without the role policies the harness picks its own.
        roles = exports if role_policies else {}
        result = subprocess.run(
            ["bash", "-eu", "-c", self.script],
            cwd=ROOT,
            env=dict(
                self.env | cell["env"]["common"],
                ROUTER_POLICY=policy or exports["ROUTER_POLICY"],
                ROUTER_PREFILL_POLICY=roles.get("ROUTER_PREFILL_POLICY", ""),
                ROUTER_DECODE_POLICY=roles.get("ROUTER_DECODE_POLICY", ""),
                ATOMESH_MESH_BINARY="/test/atomesh",
                ATOM_PD_RANK_MAPPING_POLICY=rank_mapping,
                BENCHMARK_KIND=kind or exports["BENCHMARK_KIND"],
                PREFILL_EXTRA_SERVER_ARGS=exports["PREFILL_EXTRA_SERVER_ARGS"],
                DECODE_EXTRA_SERVER_ARGS=exports["DECODE_EXTRA_SERVER_ARGS"],
                xP=exports["PREFILL_WORKERS"],
                ROUTER_PORT="8000",
                PROMETHEUS_PORT="29100",
                RUNTIME_LOG_DIR="/tmp",
            ),
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return [
            line[4:] for line in result.stdout.splitlines() if line.startswith("ARG:")
        ]

    def test_all_v4_concurrencies_launch_agentic_prefill_and_least_load_decode(self):
        self.assertEqual(
            {tuple(cell["concurrency"]) for cell in self.cells},
            {(1,), (2,), (16,), (32,), (128,), (192,), (256,)},
        )
        # Agentic reads only the eviction interval; cache_aware thresholds are not passed.
        expected = {
            "--policy": "cache_aware",
            "--prefill-policy": "agentic",
            "--decode-policy": "least_load",
            "--eviction-interval": "300",
            "--atom-pd-rank-mapping-policy": "none",
        }
        for cell in self.cells:
            with self.subTest(concurrency=cell["concurrency"]):
                args = self.router_args(cell)
                self.assertIn("--dp-aware", args)
                for flag in (
                    "--cache-threshold",
                    "--balance-abs-threshold",
                    "--balance-rel-threshold",
                ):
                    self.assertNotIn(flag, args)
                for flag, value in expected.items():
                    self.assertEqual(args.count(flag), 1)
                    self.assertEqual(args[args.index(flag) + 1], value)

    def test_dropping_the_role_policies_restores_cache_aware_on_both_roles(self):
        expected = {
            "--policy": "cache_aware",
            "--prefill-policy": "cache_aware",
            "--decode-policy": "cache_aware",
            "--cache-threshold": "0.8",
            "--balance-rel-threshold": "2.0",
            "--eviction-interval": "300",
            "--atom-pd-rank-mapping-policy": "none",
        }
        for cell in self.cells:
            with self.subTest(concurrency=cell["concurrency"]):
                expected["--balance-abs-threshold"] = (
                    "40" if cell["concurrency"] == [256] else "20"
                )
                self.assertEqual(cell["service"]["router"]["policy"], "cache_aware")
                args = self.router_args(cell, role_policies=False)
                self.assertIn("--dp-aware", args)
                self.assertNotIn("dp_sticky", args)
                for flag, value in expected.items():
                    self.assertEqual(args.count(flag), 1)
                    self.assertEqual(args[args.index(flag) + 1], value)

    def test_weekly_service_capacity_and_performance_settings(self):
        for cell in self.cells:
            with self.subTest(concurrency=cell["concurrency"]):
                concurrency = cell["concurrency"][0]
                slots = max(32, concurrency * 2)
                self.assertEqual(cell["suite"], "weekly")
                self.assertEqual(cell["num_nodes"], 2)
                self.assertEqual(cell["server_args"]["max_num_seqs"], slots)
                self.assertEqual(cell["server_args"]["decode_max_num_seqs"], slots)
                self.assertEqual(
                    cell["server_args"]["spec_decode_acceptance_length"], 3.01
                )
                self.assertFalse(cell["run_eval"])
                self.assertFalse(cell["eval_only"])
                for role in ("prefill", "decode"):
                    service = cell["service"][role]
                    self.assertEqual(service["workers"], 1)
                    self.assertEqual(service["tp"], 8)
                    self.assertIn("--enable-dp-attention", service["extra_args"])
                    connector = cell["env"][role][f"{role.upper()}_KV_TRANSFER_CONFIG"]
                    self.assertIn('"kv_connector":"mooncake"', connector)
                    self.assertNotIn("lmcache", connector.lower())
                self.assertEqual(
                    json.loads(cell["service"]["decode"]["cudagraph"]),
                    list(range(1, slots // 8 + 1)),
                )

    def test_existing_agentic_dpa_default_remains_sticky(self):
        args = self.router_args(self.cells[0], policy="random", role_policies=False)
        self.assertEqual(args[args.index("--policy") + 1], "dp_sticky")
        self.assertIn("--dp-aware", args)

    def test_one_role_policy_keeps_the_harness_default_for_the_other(self):
        cell = json.loads(json.dumps(self.cells[0]))  # do not mutate shared cells
        cases = [
            # (main policy, prefill, decode, expected prefill, expected decode)
            ("random", "", "least_load", None, "least_load"),
            ("cache_aware", "agentic", "", "agentic", "cache_aware"),
            ("cache_aware", "", "least_load", "cache_aware", "least_load"),
        ]
        for policy, prefill, decode, want_prefill, want_decode in cases:
            with self.subTest(policy=policy, prefill=prefill, decode=decode):
                cell["service"]["router"] = {
                    "policy": policy,
                    "prefill_policy": prefill,
                    "decode_policy": decode,
                }
                args = self.router_args(cell)
                # Without --prefill-policy, prefill falls back to --policy dp_sticky.
                main = "dp_sticky" if policy == "random" else policy
                self.assertEqual(args[args.index("--policy") + 1], main)
                if want_prefill is None:
                    self.assertNotIn("--prefill-policy", args)
                else:
                    self.assertEqual(
                        args[args.index("--prefill-policy") + 1], want_prefill
                    )
                self.assertEqual(args[args.index("--decode-policy") + 1], want_decode)
                self.assertIn("--dp-aware", args)
                # cache_aware thresholds go out whenever one role still uses cache_aware.
                self.assertEqual("--cache-threshold" in args, policy == "cache_aware")

    def test_dpa_2p1d_case_names_both_role_policies(self):
        for mapping in ("none", "idx2idx"):
            with self.subTest(rank_mapping=mapping):
                args = self.router_args(self.dpa_2p1d, rank_mapping=mapping)
                self.assertEqual(args[args.index("--policy") + 1], "random")
                self.assertEqual(args[args.index("--prefill-policy") + 1], "agentic")
                self.assertEqual(args[args.index("--decode-policy") + 1], "least_load")
                # The one decode server's DP ranks are routing targets only
                # under idx2idx; with none, least_load has a single candidate.
                self.assertEqual("--dp-aware" in args, mapping == "idx2idx")

    def test_multi_prefill_agentic_case_keeps_or_replaces_sticky_prefill(self):
        args = self.router_args(self.agentic_2p1d)
        self.assertEqual(args[args.index("--policy") + 1], "random")
        self.assertEqual(args[args.index("--prefill-policy") + 1], "dp_sticky")
        self.assertNotIn("--decode-policy", args)
        cell = json.loads(json.dumps(self.agentic_2p1d))
        cell["service"]["router"]["prefill_policy"] = "agentic"
        args = self.router_args(cell)
        self.assertEqual(args.count("--prefill-policy"), 1)
        self.assertEqual(args[args.index("--prefill-policy") + 1], "agentic")

    def test_non_agentic_policy_is_preserved(self):
        args = self.router_args(
            self.cells[0], policy="random", kind="random", role_policies=False
        )
        self.assertEqual(args[args.index("--policy") + 1], "random")
        self.assertNotIn("dp_sticky", args)


if __name__ == "__main__":
    unittest.main()
