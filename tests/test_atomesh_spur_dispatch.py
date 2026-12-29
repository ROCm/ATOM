# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""Exercise the batch/worker entry points without a scheduler or Docker."""

import json
import os
import shutil
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

import yaml
from atomesh_workflow_helpers import github_expressions
from wait_helpers import WAIT_S

ROOT = Path(__file__).resolve().parents[1]
JOB_SCRIPT = ROOT / ".github/scripts/atomesh/pd_slurm_job.sh"
TEMPLATE = ROOT / ".github/workflows/atomesh-benchmark-tmpl.yaml"


class SpurDispatchTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        scripts = self.root / "repo with spaces/.github/scripts/atomesh"
        scripts.mkdir(parents=True)
        self.script = scripts / JOB_SCRIPT.name
        shutil.copyfile(JOB_SCRIPT, self.script)
        for helper in ("pd_job_result.py", "cap_log.py"):
            shutil.copyfile(JOB_SCRIPT.with_name(helper), scripts / helper)
        (scripts / "setup_mesh.sh").write_text("echo /fake/atomesh\n")
        self.bin_dir = self.root / "bin"
        self.bin_dir.mkdir()
        self.write_tool(
            "ip",
            """
            import os

            rank = int(os.environ["SPUR_TASK_OFFSET"])
            interface = "eno0" if rank == 0 else "enp5s0"
            print("1: lo inet 127.0.0.1/8 scope host lo")
            print(f"2: eno1 inet 10.13.0.{rank + 1}/21 scope global eno1")
            if not os.environ.get("MISSING_NODE_INTERFACE"):
                print(f"3: {interface} inet 10.19.0.{rank + 1}/21 scope global {interface}")
            """,
        )
        self.write_tool(
            "srun",
            """
            import json
            import os
            import subprocess
            import sys
            from pathlib import Path

            root = Path(os.environ["TEST_ROOT"])
            if "--spur-preflight" in sys.argv:
                with (root / "preflight.json").open("x") as stream:
                    json.dump(sys.argv[1:], stream)
                sys.exit(int(os.environ.get("PREFLIGHT_RC", "0")))
            # A recursive worker dispatch must fail, rather than fork forever.
            with (root / "dispatch.json").open("x") as stream:
                json.dump(sys.argv[1:], stream)
            if os.environ.get("DISPATCH_RC"):
                sys.exit(int(os.environ["DISPATCH_RC"]))
            args = sys.argv[1:]
            nodes = int(next(a.split("=")[1] for a in args if a.startswith("--nodes=")))
            command = args[args.index("bash"):]
            workers = []
            for rank in range(nodes):
                env = dict(os.environ, SPUR_TASK_OFFSET=str(rank),
                           SLURM_PROCID=str(rank), SLURM_STEP_ID="0")
                workers.append(subprocess.Popen(command, env=env))
            codes = [worker.wait() for worker in workers]
            sys.exit(next((code for code in codes if code), 0))
            """,
        )
        self.write_tool(
            "scontrol",
            """
            import os
            import sys
            from pathlib import Path

            counter = Path(os.environ["TEST_ROOT"]) / "scontrol.count"
            index = int(counter.read_text()) if counter.exists() else 0
            counter.write_text(str(index + 1))
            states = os.environ.get("SCONTROL_STATES", "RUNNING").split(",")
            state = states[min(index, len(states) - 1)]
            if state == "FAIL":
                sys.exit(1)
            job = sys.argv[sys.argv.index("job") + 1]
            print(f"JobId={job} JobName=test\\n   JobState={state} Reason=None")
            """,
        )
        self.write_tool(
            "docker",
            """
            import json
            import os
            import sys
            from pathlib import Path

            rank = os.environ["SPUR_TASK_OFFSET"]
            with (Path(os.environ["TEST_ROOT"]) / ("docker-" + rank + ".jsonl")).open("a") as stream:
                stream.write(json.dumps(sys.argv[1:]) + "\\n")
            if sys.argv[1:3] == ["image", "inspect"] and os.environ.get("FAKE_IMAGE_ID"):
                print(os.environ["FAKE_IMAGE_ID"])
            if sys.argv[1] == "run" and "--entrypoint" in sys.argv and "test-image" in sys.argv:
                import io
                import tarfile
                buffer = io.BytesIO()
                with tarfile.open(fileobj=buffer, mode="w") as archive:
                    data = b"kernel"
                    info = tarfile.TarInfo("./launch_gemm_0/abc.pkl")
                    info.size = len(data)
                    archive.addfile(info, io.BytesIO(data))
                sys.stdout.buffer.write(buffer.getvalue())
                sys.exit(0)
            if sys.argv[1] == "run" and os.environ.get("CONTAINER_LOG_BYTES"):
                size = int(os.environ["CONTAINER_LOG_BYTES"])
                sys.stdout.write("container stdout start\\n" + "x" * size)
                sys.stdout.flush()
                sys.stderr.write("container stderr end\\n")
            if sys.argv[1] == "run" and rank == os.environ.get("FAIL_RANK"):
                sys.exit(7)
            phase = os.environ.get("FAIL_PHASE")
            if sys.argv[1] == "run" and phase and f"ATOMESH_EXECUTION_PHASE={phase}" in sys.argv:
                sys.exit(8)
            """,
        )
        # Idle GPUs: a worker waits up to ATOMESH_GPU_IDLE_WAIT_SECONDS while
        # one holds memory, and the host's own amd-smi reports whatever else
        # runs on its GPUs. A test that needs a busy GPU writes its own stub.
        self.write_tool(
            "amd-smi", 'print("GPU  XCP  VRAM_USED   VRAM_FREE  VRAM_TOTAL    VRAM%")'
        )
        self.write_tool("rocm-smi", "")
        self.env = {
            "PATH": f"{self.bin_dir}:{os.environ['PATH']}",
            "TEST_ROOT": str(self.root),
            "GITHUB_WORKSPACE": str(scripts.parents[2]),
            "LOG_ROOT": str(self.root / "logs"),
            "SLURM_JOB_ID": "42",
            "SPUR_JOB_ID": "42",
            "ATOMESH_RUN_TOKEN": "test-submission",
            "SPUR_TASK_OFFSET": "0",
            "SPUR_PEER_NODES": "10.19.0.1:6818,10.19.0.2:6818",
            "SPUR_NODELIST": "prefill-node,decode-node",
            "NUM_NODES": "2",
            "ATOMESH_CELL_ID": "test-cell",
            "MODEL_NAME": "test-model",
            "BACKEND": "atom",
            "TOPOLOGY": "1p1d",
            "DISPLAY_TOPOLOGY": "1P1D-TP8",
            "DOCKER_IMAGE": "test-image",
            "PREFILL_WORKERS": "1",
            "DECODE_WORKERS": "1",
            "PREFILL_TP": "8",
            "DECODE_TP": "8",
        }
        self.run_dir = self.root / "logs/slurm_job-42"

    def write_tool(self, name, body):
        tool = self.bin_dir / name
        tool.write_text("#!/usr/bin/env python3\n" + textwrap.dedent(body))
        tool.chmod(0o755)

    def run_job(self, *args, expected_rc=0, **env):
        result = subprocess.run(
            ["bash", str(self.script), *args],
            env={**self.env, **env},
            capture_output=True,
            text=True,
            timeout=WAIT_S,
            check=False,
        )
        self.assertEqual(result.returncode, expected_rc, result.stdout + result.stderr)
        return result

    def docker_calls(self, rank):
        return [
            json.loads(line)
            for line in (self.root / f"docker-{rank}.jsonl").read_text().splitlines()
        ]

    def test_eval_only_pulls_image_and_runs_only_eval_on_both_workers(self):
        self.run_job(EVAL_ONLY="true", RUN_EVAL="true", EVAL_TASK="gsm8k")
        for rank in range(2):
            calls = self.docker_calls(rank)
            self.assertEqual(calls.count(["pull", "test-image"]), 1)
            runs = [call for call in calls if call[0] == "run"]
            self.assertEqual(len(runs), 1)
            self.assertIn("ATOMESH_EXECUTION_PHASE=eval", runs[0])
            self.assertIn("ATOMESH_SERVICE_PORT_OFFSET=1000", runs[0])

    def test_eval_only_rejects_disabled_eval(self):
        self.run_job(EVAL_ONLY="true", RUN_EVAL="false", expected_rc=2)
        self.assertFalse((self.root / "dispatch.json").exists())

    def test_eval_only_rejects_invalid_port_offset(self):
        self.run_job(
            EVAL_ONLY="1",
            RUN_EVAL="1",
            ATOMESH_RESTART_PORT_OFFSET="invalid",
            expected_rc=2,
        )
        self.assertFalse((self.root / "dispatch.json").exists())

    def test_batch_dispatches_both_workers_and_preserves_topology(self):
        self.run_job()
        dispatch = json.loads((self.root / "dispatch.json").read_text())
        for option in ("--nodes=2", "--ntasks=2", "--ntasks-per-node=1"):
            self.assertIn(option, dispatch)
        for rank in range(2):
            calls = self.docker_calls(rank)
            runs = [call for call in calls if call[0] == "run"]
            self.assertEqual(len(runs), 1)
            self.assertIn(f"NODE_RANK={rank}", runs[0])
            self.assertIn("NODE0_ADDR=10.19.0.1", runs[0])
            self.assertIn("IPADDRS=10.19.0.1,10.19.0.2", runs[0])
            interface = "eno0" if rank == 0 else "enp5s0"
            self.assertIn(f"NCCL_SOCKET_IFNAME=={interface}", runs[0])
            self.assertIn(f"MORI_SOCKET_IFNAME={interface}", runs[0])
            # Otherwise gloo advertises the hostname's 127.0.1.1 to its peers.
            self.assertIn(f"GLOO_SOCKET_IFNAME={interface}", runs[0])
            # MoRI reads neither NCCL_IB_HCA nor NCCL_IB_GID_INDEX.
            hcas = ",".join(f"ionic_{index}" for index in range(8))
            self.assertIn(f"MORI_RDMA_DEVICES={hcas}", runs[0])
            self.assertIn("MORI_IB_GID_INDEX=1", runs[0])
            self.assertIn(["rm", "-f", f"atomesh-test-cell-42-{rank}"], calls)
            self.assertEqual((self.run_dir / f"rank-rc-{rank}").read_text(), "0\n")
            result = json.loads(
                (self.run_dir / f"rank-workload-{rank}.json").read_text()
            )
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["run_token"], "test-submission")

    def test_worker_does_not_dispatch_again(self):
        self.run_job("--spur-worker", SPUR_TASK_OFFSET="1")
        self.assertFalse((self.root / "dispatch.json").exists())
        self.assertFalse((self.root / "docker-0.jsonl").exists())
        self.assertEqual((self.run_dir / "rank-rc-1").read_text(), "0\n")

    def test_decode_failure_reaches_batch_exit_and_rank_status(self):
        self.run_job(expected_rc=7, FAIL_RANK="1")
        self.assertEqual((self.run_dir / "rank-rc-1").read_text(), "7\n")
        result = json.loads((self.run_dir / "rank-workload-1.json").read_text())
        self.assertEqual(result["status"], "running")
        self.assertIn(["rm", "-f", "atomesh-test-cell-42-1"], self.docker_calls(1))

    def scontrol_queries(self):
        counter = self.root / "scontrol.count"
        return int(counter.read_text()) if counter.exists() else 0

    def test_dispatch_waits_until_controller_reports_running(self):
        result = self.run_job(
            SCONTROL_STATES="PENDING,CONFIGURING,RUNNING",
            ATOMESH_SPUR_RUNNING_POLL_INTERVAL="0",
        )
        self.assertEqual(self.scontrol_queries(), 3)
        self.assertIn("controller state is now RUNNING", result.stdout)
        self.assertTrue((self.root / "dispatch.json").exists())

    def test_dispatch_proceeds_after_pending_timeout(self):
        result = self.run_job(
            SCONTROL_STATES="PENDING", ATOMESH_SPUR_RUNNING_TIMEOUT="0"
        )
        self.assertIn("still PENDING after 0s", result.stderr)
        self.assertTrue((self.root / "dispatch.json").exists())

    def test_unavailable_controller_does_not_delay_dispatch(self):
        self.run_job(SCONTROL_STATES="FAIL")
        self.assertEqual(self.scontrol_queries(), 1)
        self.assertTrue((self.root / "dispatch.json").exists())

    def test_worker_does_not_query_controller(self):
        self.run_job("--spur-worker", SCONTROL_STATES="PENDING")
        self.assertEqual(self.scontrol_queries(), 0)

    def test_dispatch_failure_is_not_reported_as_success(self):
        self.run_job(expected_rc=9, DISPATCH_RC="9")
        self.assertFalse((self.root / "docker-0.jsonl").exists())

    def test_preflight_runs_on_every_node_before_dispatch(self):
        self.run_job()
        preflight = json.loads((self.root / "preflight.json").read_text())
        for option in ("--nodes=2", "--ntasks=2", "--ntasks-per-node=1"):
            self.assertIn(option, preflight)

    def test_preflight_failure_stops_before_workers(self):
        self.run_job(expected_rc=1, PREFLIGHT_RC="1")
        self.assertFalse((self.root / "dispatch.json").exists())
        self.assertFalse((self.root / "docker-0.jsonl").exists())
        self.assertEqual(
            (self.run_dir / ".spur-dispatch-test-submission/rc").read_text(), "1\n"
        )

    def test_preflight_records_busy_gpu_host(self):
        self.write_tool(
            "amd-smi",
            """
            print("GPU  XCP  VRAM_USED   VRAM_FREE  VRAM_TOTAL    VRAM%")
            print("  0    0   84003 MB   210589 MB   294592 MB  28.52 %")
            """,
        )
        result = self.run_job(
            "--spur-preflight", expected_rc=1, ATOMESH_GPU_IDLE_WAIT_SECONDS="0"
        )
        self.assertIn("GPU 0 already uses 84003 MB VRAM", result.stderr)
        self.assertEqual(len(list((self.run_dir / "gpu-busy").iterdir())), 1)

    def preflight_with_gpu_holder(self, squeue_jobs="", kill="1", **env):
        """Preflight on a host where one live process has the GPUs open."""
        holder = subprocess.Popen(["sleep", "60"])
        self.addCleanup(holder.wait)
        self.addCleanup(holder.kill)
        kfd = self.root / "kfd"
        (kfd / str(holder.pid)).mkdir(parents=True)
        self.write_tool(
            "squeue",
            """
            import os
            import sys

            if os.environ.get("SQUEUE_FAIL"):
                sys.exit(1)
            print(os.environ["SQUEUE_JOBS"])
            """,
        )
        result = self.run_job(
            "--spur-preflight",
            ATOMESH_KILL_GPU_HOLDERS=kill,
            ATOMESH_KFD_PROC_DIR=str(kfd),
            ATOMESH_GPU_IDLE_WAIT_SECONDS="0",
            SQUEUE_JOBS=squeue_jobs,
            **env,
        )
        return holder, result

    def assert_killed(self, holder, result):
        self.assertEqual(holder.wait(timeout=WAIT_S), -9, result.stdout + result.stderr)
        self.assertIn(f"killed pid {holder.pid}", result.stdout)

    def test_manual_preflight_kills_gpu_holders_beside_another_users_job(self):
        holder, result = self.preflight_with_gpu_holder(
            f"7 {os.getuid() + 1} other RUNNING"
        )
        self.assert_killed(holder, result)
        self.assertIn("also lists other's job 7 (RUNNING)", result.stdout)

    def test_manual_preflight_kills_gpu_holders_when_squeue_fails(self):
        holder, result = self.preflight_with_gpu_holder(SQUEUE_FAIL="1")
        self.assert_killed(holder, result)
        self.assertIn("did not answer", result.stdout)

    def test_manual_preflight_does_not_count_its_own_job_as_another(self):
        holder, result = self.preflight_with_gpu_holder(f"42 {os.getuid()} me RUNNING")
        self.assert_killed(holder, result)

    def test_manual_preflight_keeps_gpu_holders_beside_a_sibling_job(self):
        holder, result = self.preflight_with_gpu_holder(
            f"42 {os.getuid()} me RUNNING\n"
            f"6 {os.getuid() + 1} other RUNNING\n"
            f"7 {os.getuid()} me RUNNING"
        )
        self.assertIsNone(holder.poll())
        self.assertIn("keep GPU holders", result.stdout)
        self.assertNotIn("killed too", result.stdout)

    def test_other_runs_leave_gpu_holders_alone(self):
        holder, result = self.preflight_with_gpu_holder(kill="0")
        self.assertIsNone(holder.poll())
        self.assertNotIn("kill GPU holders", result.stdout)

    def test_large_container_output_stays_in_shared_log(self):
        size = 33 * 1024 * 1024
        result = self.run_job("--spur-worker", CONTAINER_LOG_BYTES=str(size))
        log = self.run_dir / "rank-0/container.log"
        self.assertEqual(
            log.read_bytes(),
            b"container stdout start\n" + b"x" * size + b"container stderr end\n",
        )
        output = result.stdout + result.stderr
        self.assertLess(len(output.encode()), 4096)
        self.assertIn(str(log), output)
        self.assertIn("phase=combined exited rc=0", output)
        self.assertNotIn("container stdout start", output)
        self.assertNotIn("container stderr end", output)

    def test_large_failure_output_is_bounded_and_preserves_exit_code(self):
        size = 33 * 1024 * 1024
        result = self.run_job(
            "--spur-worker", CONTAINER_LOG_BYTES=str(size), FAIL_RANK="0", expected_rc=7
        )
        log = self.run_dir / "rank-0/container.log"
        content = log.read_bytes()
        self.assertEqual(
            content,
            b"container stdout start\n" + b"x" * size + b"container stderr end\n",
        )
        self.assertIn(content[-16384:].decode(), result.stderr)
        self.assertLess(len((result.stdout + result.stderr).encode()), 20 * 1024)
        self.assertNotIn("container stdout start", result.stdout + result.stderr)
        self.assertEqual((self.run_dir / "rank-rc-0").read_text(), "7\n")
        status = json.loads((self.run_dir / "rank-workload-0.json").read_text())
        self.assertEqual(status["status"], "running")

    def test_runaway_container_log_is_capped_and_container_killed(self):
        limit = 1024 * 1024
        result = self.run_job(
            "--spur-worker",
            CONTAINER_LOG_BYTES=str(8 * limit),
            ATOMESH_CONTAINER_LOG_MAX_BYTES=str(limit),
        )
        content = (self.run_dir / "rank-0/container.log").read_bytes()
        self.assertTrue(content.startswith(b"container stdout start\n"))
        self.assertIn(b"container log reached 1048576 bytes", content)
        self.assertLess(len(content), limit + 1024)
        self.assertNotIn(b"container stderr end", content)
        self.assertIn("log exceeded 1048576 bytes", result.stderr)
        self.assertIn(["kill", "atomesh-test-cell-42-0"], self.docker_calls(0))

    def test_log_summary_failure_does_not_replace_container_exit_code(self):
        self.write_tool("tail", "raise SystemExit(23)")
        self.run_job("--spur-worker", FAIL_RANK="0", expected_rc=7)
        self.assertEqual((self.run_dir / "rank-rc-0").read_text(), "7\n")

    def test_invalid_worker_context_fails_before_docker(self):
        for env in (
            {"SPUR_TASK_OFFSET": ""},
            {"SPUR_TASK_OFFSET": "2"},
            {"SPUR_TASK_OFFSET": "invalid"},
            {"SPUR_PEER_NODES": ""},
        ):
            with self.subTest(env=env):
                result = self.run_job("--spur-worker", expected_rc=2, **env)
                self.assertIn("ERROR:", result.stderr)
        self.assertFalse(list(self.root.glob("docker-*.jsonl")))

    def test_single_node_allocation(self):
        self.run_job(
            NUM_NODES="1", SPUR_NODELIST="node0", SPUR_PEER_NODES="10.19.0.1:6818"
        )
        self.assertEqual((self.run_dir / "rank-rc-0").read_text(), "0\n")
        self.assertFalse((self.root / "docker-1.jsonl").exists())

    def test_explicit_nccl_interface_override_is_preserved(self):
        self.run_job(
            "--spur-worker",
            NCCL_SOCKET_IFNAME="=custom0,custom1",
        )
        run = next(call for call in self.docker_calls(0) if call[0] == "run")
        self.assertIn("NCCL_SOCKET_IFNAME==custom0,custom1", run)
        self.assertIn("MORI_SOCKET_IFNAME=eno0", run)

    def test_explicit_mori_interface_override_is_preserved(self):
        self.run_job("--spur-worker", MORI_SOCKET_IFNAME="custom0")
        run = next(call for call in self.docker_calls(0) if call[0] == "run")
        self.assertIn("NCCL_SOCKET_IFNAME==eno0", run)
        self.assertIn("MORI_SOCKET_IFNAME=custom0", run)
        self.assertIn("GLOO_SOCKET_IFNAME=custom0", run)

    def test_explicit_gloo_interface_override_is_preserved(self):
        self.run_job("--spur-worker", GLOO_SOCKET_IFNAME="custom2")
        run = next(call for call in self.docker_calls(0) if call[0] == "run")
        self.assertIn("NCCL_SOCKET_IFNAME==eno0", run)
        self.assertIn("MORI_SOCKET_IFNAME=eno0", run)
        self.assertIn("GLOO_SOCKET_IFNAME=custom2", run)

    def test_explicit_interfaces_skip_address_lookup(self):
        self.run_job(
            "--spur-worker",
            NCCL_SOCKET_IFNAME="=custom0",
            MORI_SOCKET_IFNAME="custom1",
            MISSING_NODE_INTERFACE="1",
        )
        run = next(call for call in self.docker_calls(0) if call[0] == "run")
        self.assertIn("NCCL_SOCKET_IFNAME==custom0", run)
        self.assertIn("MORI_SOCKET_IFNAME=custom1", run)
        self.assertIn("GLOO_SOCKET_IFNAME=custom1", run)

    def test_flydsl_aot_cache_is_extracted_once_and_mounted(self):
        aot_root = self.root / "flydsl-aot"
        for _ in range(2):
            self.run_job(
                "--spur-worker",
                FAKE_IMAGE_ID="sha256:0123456789abcdef0123",
                ATOMESH_FLYDSL_AOT_ROOT=str(aot_root),
            )
        cache = aot_root / "0123456789abcdef"
        self.assertEqual((cache / "launch_gemm_0/abc.pkl").read_bytes(), b"kernel")
        self.assertTrue((cache / ".complete").exists())
        runs = [call for call in self.docker_calls(0) if call[0] == "run"]
        extracts = [run for run in runs if "--entrypoint" in run]
        self.assertEqual(len(extracts), 1)
        workers = [run for run in runs if "--entrypoint" not in run]
        self.assertEqual(len(workers), 2)
        for run in workers:
            self.assertIn(f"{cache}:/opt/atomesh/flydsl-aot", run)
            self.assertIn("ATOMESH_FLYDSL_AOT_DIR=/opt/atomesh/flydsl-aot", run)

    def test_missing_node_interface_fails_before_container_start(self):
        result = self.run_job(
            "--spur-worker", expected_rc=2, MISSING_NODE_INTERFACE="1"
        )
        self.assertIn("cannot find a local IPv4 interface", result.stderr)
        self.assertFalse(any(call[0] == "run" for call in self.docker_calls(0)))
        self.assertEqual((self.run_dir / "rank-rc-0").read_text(), "2\n")

    def test_benchmark_and_eval_phases_run_on_each_worker(self):
        self.run_job(
            BENCHMARK_KIND="aiperf_agentic", RUN_EVAL="true", EVAL_TASK="gsm8k"
        )
        for rank in range(2):
            runs = [call for call in self.docker_calls(rank) if call[0] == "run"]
            self.assertEqual(len(runs), 2)
            self.assertIn("ATOMESH_EXECUTION_PHASE=benchmark", runs[0])
            self.assertIn("ATOMESH_SERVICE_PORT_OFFSET=0", runs[0])
            self.assertIn("ATOMESH_EXECUTION_PHASE=eval", runs[1])
            self.assertIn("ATOMESH_SERVICE_PORT_OFFSET=1000", runs[1])
            interface = "eno0" if rank == 0 else "enp5s0"
            for run in runs:
                self.assertIn(f"MORI_SOCKET_IFNAME={interface}", run)

    def test_eval_failure_after_benchmark_does_not_publish_completion(self):
        self.run_job(
            BENCHMARK_KIND="aiperf_agentic",
            RUN_EVAL="true",
            EVAL_TASK="gsm8k",
            FAIL_PHASE="eval",
            expected_rc=8,
        )
        for rank in range(2):
            runs = [call for call in self.docker_calls(rank) if call[0] == "run"]
            self.assertEqual(len(runs), 2)
            result = json.loads(
                (self.run_dir / f"rank-workload-{rank}.json").read_text()
            )
            self.assertEqual(result["status"], "running")
            self.assertEqual((self.run_dir / f"rank-rc-{rank}").read_text(), "8\n")


class KillGpuHoldersSwitchTest(unittest.TestCase):
    def test_only_manual_runs_kill_gpu_holders(self):
        steps = yaml.safe_load(TEMPLATE.read_text())["jobs"]["benchmark"]["steps"]
        step = next(s for s in steps if s.get("name") == "Run Slurm benchmark cell")
        switch = step["env"]["ATOMESH_KILL_GPU_HOLDERS"]
        self.assertEqual(github_expressions(switch, "workflow_dispatch"), "1")
        for event in ("schedule", "push", "pull_request"):
            self.assertEqual(github_expressions(switch, event), "0", event)


if __name__ == "__main__":
    unittest.main()
