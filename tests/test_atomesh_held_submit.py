# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOMESH_SUBMIT_MODE=held: workers start over ssh under a pool lease, no sbatch."""

import json
import os
import signal
import subprocess
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
HELD = ROOT / ".github/scripts/atomesh/pd_held_submit.sh"
HELPERS = ROOT / ".github/scripts/slurm_submit_helpers.sh"
WORKFLOW = ROOT / ".github/workflows/atomesh-benchmark.yaml"
TEMPLATE = ROOT / ".github/workflows/atomesh-benchmark-tmpl.yaml"

# ssh runs the remote command here, as the named host; gpool logs its calls.
FAKE_SSH = """
#!/usr/bin/env bash
while [[ "$1" == -* ]]; do
  if [[ "$1" == "-o" ]]; then shift 2; else shift; fi
done
host="$1"; shift
[[ " ${UNREACHABLE:-} " == *" ${host} "* ]] && exit 255
FAKE_HOST="${host}" exec bash -c "$*"
"""
FAKE_IP = """
#!/usr/bin/env bash
echo "1.1.1.1 via 10.0.0.254 dev eth0 src 10.0.0.${FAKE_HOST##*g} uid 0"
"""
FAKE_GPOOL = """
#!/usr/bin/env bash
echo "$*" >> "${GPOOL_CALLS}"
case "$1" in
  status) cat "${GPOOL_STATUS}" ;;
  acquire) [[ "${GPOOL_REFUSE:-0}" == 1 ]] && { echo "gpool: timed out"; exit 2; }
           echo "GRANTED Labc123"; echo "  pit2-p03-g01  GPUs 0-7" ;;
  release) echo "tracking=${RUNNER_TRACKING_ID:-none}" > "${GPOOL_CALLS}.release-env"
           exit 0 ;;
esac
"""
FAKE_JOB = """
#!/usr/bin/env bash
set -euo pipefail
run_dir="${LOG_ROOT}/slurm_job-${SPUR_JOB_ID}"
case "$1" in
  --spur-preflight)
    echo "preflight ${FAKE_HOST} rank=${SPUR_TASK_OFFSET} kill=${ATOMESH_KILL_GPU_HOLDERS}"
    if [[ " ${BUSY:-} " == *" ${FAKE_HOST} "* ]]; then
      mkdir -p "${run_dir}/gpu-busy"; touch "${run_dir}/gpu-busy/${FAKE_HOST}"; exit 1
    fi ;;
  --spur-worker)
    echo "worker ${FAKE_HOST} rank=${SPUR_TASK_OFFSET} peers=${SPUR_PEER_NODES} nodes=${SPUR_NODELIST} cell=${ATOMESH_CELL_ID} extra=${CELL_EXTRA}"
    [[ "${FAIL_RANK:-}" == "${SPUR_TASK_OFFSET}" ]] && exit 7
    sleep "${WORKER_SECONDS:-0}"
    exit 0 ;;
esac
"""
DRIVER = """
set -euo pipefail
REPO_ROOT="{root}"; JOB_SCRIPT="{job}"
export RESULT_DIR="{tmp}/results" LOG_ROOT="{tmp}/logs" ATOMESH_CELL_ID=cell-a NUM_NODES=2
export SLURM_TIME_LIMIT=06:00:00 CELL_EXTRA="two words 'quoted'"
export NODE_LIST="${{NODE_LIST-pit2-p03-g01,pit2-p03-g02}}"
mkdir -p "${{RESULT_DIR}}" "${{LOG_ROOT}}"
IFS=',' read -r -a NODE_ARRAY <<< "${{NODE_LIST}}"
SLURM_JOB_ACTIVE=0
source "{helpers}"
source "{held}"
rc=0; held_submit || rc=$?
echo "RESULT rc=${{rc}} state=${{SLURM_STATE:-none}} job_rc=${{SBATCH_RC:-none}}"
"""


class HeldSubmitTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        for name, body in (("ssh", FAKE_SSH), ("ip", FAKE_IP), ("gpool", FAKE_GPOOL)):
            tool = self.bin / name
            tool.write_text(textwrap.dedent(body).lstrip())
            tool.chmod(0o755)
        self.job = self.tmp / "job.sh"
        self.job.write_text(textwrap.dedent(FAKE_JOB).lstrip())
        self.calls = self.tmp / "gpool.calls"
        self.calls.write_text("")
        self.status = self.tmp / "gpool.status"
        self.status.write_text(
            "NODE  HOLD  HOLD ENDS  GPUs  STATUS\n"
            "g01   a     11-30 06:00+  0-7   free\n"
            "g02   a     11-30 06:00+  0-7   free\n"
        )

    def run_held(self, **env):
        driver = DRIVER.format(
            root=ROOT, job=self.job, tmp=self.tmp, helpers=HELPERS, held=HELD
        )
        full_env = {
            **os.environ,
            "PATH": f"{self.bin}:{os.environ['PATH']}",
            "ATOMESH_GPOOL_BIN": str(self.bin / "gpool"),
            "GPOOL_CALLS": str(self.calls),
            "GPOOL_STATUS": str(self.status),
            "ATOMESH_HELD_POLL_SECONDS": "0.2",
            **env,
        }
        return subprocess.run(
            ["bash", "-c", driver],
            check=False,
            env=full_env,
            text=True,
            capture_output=True,
            timeout=120,
        )

    def gpool_calls(self):
        return [line.split()[0] for line in self.calls.read_text().splitlines()]

    def test_workers_run_on_each_node_under_one_lease(self):
        result = self.run_held()
        out = result.stdout
        self.assertIn("RESULT rc=0 state=COMPLETED job_rc=0", out, result.stderr)
        self.assertIn(
            "[held:0] worker pit2-p03-g01 rank=0 peers=10.0.0.01,10.0.0.02 "
            "nodes=pit2-p03-g01,pit2-p03-g02 cell=cell-a extra=two words 'quoted'",
            out,
        )
        self.assertIn("[held:1] worker pit2-p03-g02 rank=1", out)
        # A held run never kills what holds the GPUs.
        self.assertIn("preflight pit2-p03-g01 rank=0 kill=0", out)
        # One touch as the start-up begins: the pool reclaims idle GPUs.
        self.assertEqual(self.gpool_calls(), ["status", "acquire", "touch", "release"])
        acquire = self.calls.read_text().splitlines()[1]
        self.assertIn("-n 2 -g 8 --node g01,g02 -t 240m", acquire)

    def test_a_failed_rank_fails_the_cell_and_the_lease_is_released(self):
        result = self.run_held(FAIL_RANK="1")
        self.assertIn("RESULT rc=0 state=FAILED job_rc=7", result.stdout, result.stderr)
        self.assertEqual(self.gpool_calls()[-1], "release")

    def test_a_cancelled_cell_still_releases_its_lease(self):
        # The release is slow here, as when GPU memory lingers, and the
        # submitter is long dead by then: the cleanup must not die with it.
        gpool = self.bin / "gpool"
        gpool.write_text(gpool.read_text().replace("exit 0 ;;", "sleep 2; exit 0 ;;"))
        driver = DRIVER.format(
            root=ROOT, job=self.job, tmp=self.tmp, helpers=HELPERS, held=HELD
        )
        env = {
            **os.environ,
            "PATH": f"{self.bin}:{os.environ['PATH']}",
            "ATOMESH_GPOOL_BIN": str(gpool),
            "GPOOL_CALLS": str(self.calls),
            "GPOOL_STATUS": str(self.status),
            "ATOMESH_HELD_POLL_SECONDS": "0.2",
            "WORKER_SECONDS": "15",
            # The runner kills what carries this when the job ends.
            "RUNNER_TRACKING_ID": "github_test",
        }
        # To files: the workers outlive the submitter here and would keep a
        # pipe open (on a runner the job's process tree is killed).
        with open(self.tmp / "driver.log", "w") as log:
            proc = subprocess.Popen(
                ["bash", "-c", driver], env=env, stdout=log, stderr=log
            )
            deadline = time.monotonic() + 60
            while "touch" not in self.gpool_calls() and time.monotonic() < deadline:
                time.sleep(0.1)
            proc.send_signal(signal.SIGTERM)
            proc.wait(timeout=30)
        err = (self.tmp / "driver.log").read_text()
        self.assertEqual(proc.returncode, 143, err)
        self.assertNotIn("release", self.gpool_calls())
        deadline = time.monotonic() + 30
        while "release" not in self.gpool_calls() and time.monotonic() < deadline:
            time.sleep(0.2)
        self.assertEqual(self.gpool_calls()[-1], "release")
        released_with = Path(f"{self.calls}.release-env").read_text()
        self.assertEqual(released_with.strip(), "tracking=none")

    def test_busy_gpus_stop_the_cell_before_any_worker(self):
        result = self.run_held(BUSY="pit2-p03-g02")
        self.assertIn("state=FAILED", result.stdout, result.stderr)
        self.assertNotIn("worker pit2-p03", result.stdout)
        self.assertEqual(self.gpool_calls()[-1], "release")

    def test_no_lease_no_run(self):
        result = self.run_held(GPOOL_REFUSE="1")
        self.assertIn("RESULT rc=1", result.stdout, result.stderr)
        self.assertNotIn("preflight", result.stdout)

    def test_nodes_their_owner_excluded_from_the_pool_take_no_lease(self):
        self.status.write_text(
            "g01   a   11-30 06:00+        excluded: a: exclusive\n"
            "g02   a   11-30 06:00+        excluded: a: exclusive\n"
        )
        result = self.run_held()
        self.assertIn("RESULT rc=0 state=COMPLETED", result.stdout, result.stderr)
        self.assertEqual(self.gpool_calls(), ["status"])

    def test_pool_and_excluded_nodes_are_not_mixed(self):
        self.status.write_text(
            "g01   a   11-30 06:00+  0-7   free\n"
            "g02   a   11-30 06:00+        excluded: a: exclusive\n"
        )
        result = self.run_held()
        self.assertIn("RESULT rc=2", result.stdout, result.stderr)
        self.assertNotIn("worker", result.stdout)

    def test_every_rank_needs_a_named_node(self):
        result = self.run_held(NODE_LIST="pit2-p03-g01")
        self.assertIn("RESULT rc=2", result.stdout, result.stderr)
        self.assertEqual(self.gpool_calls(), [])

    def test_one_node_list_puts_the_workflow_in_held_mode(self):
        workflow = yaml.safe_load(WORKFLOW.read_text())
        held = workflow[True]["workflow_dispatch"]["inputs"]["atomesh_held_nodes"]
        self.assertEqual(held["default"], "")
        text = WORKFLOW.read_text()
        self.assertIn("inputs.atomesh_held_nodes != '' && 'held' || 'sbatch'", text)
        # Set on the matrix step alone: the config tests expand every suite.
        self.assertNotIn("ATOMESH_HELD_NODES", workflow["env"])
        steps = workflow["jobs"]["load-config"]["steps"]
        matrix = next(step for step in steps if step.get("id") == "matrix")
        self.assertIn("inputs.atomesh_held_nodes", matrix["env"]["ATOMESH_HELD_NODES"])
        # The RDMA smoke test submits with sbatch: not on held nodes.
        self.assertIn(
            "inputs.atomesh_held_nodes == ''",
            workflow["jobs"]["rdma-smoke-test"]["if"],
        )
        template = TEMPLATE.read_text()
        self.assertIn("ATOMESH_SUBMIT_MODE: ${{ inputs.submit_mode }}", template)
        self.assertIn("inputs.submit_mode != 'held' && '1' || '0'", template)

    def test_cells_take_their_nodes_from_the_held_list_in_order(self):
        env = {
            **os.environ,
            "ATOMESH_HELD_NODES": "pit2-p03-g42, pit2-p03-g53,pit2-p03-g40",
            "ATOMESH_1P1D_NODES": "",
            "ATOMESH_2P1D_NODES": "",
            "ATOMESH_SLURM_ACCOUNT": "amd-atom",
            "ATOMESH_SLURM_PARTITION": "amd-spur",
            "ATOMESH_SLURM_SUBMIT_RUNNER": "atomesh-cicd",
            "ATOMESH_LOG_ROOT": "/tmp/atomesh-logs",
            "ATOMESH_MODEL_ROOT": "/models",
            "ATOMESH_PD_RANK_MAPPING_POLICY": "none",
        }
        out = subprocess.run(
            [
                "python3",
                str(ROOT / ".github/scripts/atomesh/pd_matrix.py"),
                "--config",
                str(ROOT / ".github/benchmark/models_atomesh.yaml"),
                "--suite",
                "smoke",
                "--output",
                str(self.tmp / "matrix.json"),
            ],
            check=False,
            env=env,
            text=True,
            capture_output=True,
            timeout=120,
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        cells = json.loads((self.tmp / "matrix.json").read_text())["include"]
        self.assertTrue(cells)
        held = ["pit2-p03-g42", "pit2-p03-g53", "pit2-p03-g40"]
        for cell in cells:
            self.assertEqual(cell["nodes"], held[: cell["num_nodes"]], cell["id"])


if __name__ == "__main__":
    unittest.main()
