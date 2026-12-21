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
from wait_helpers import WAIT_S, wait_until

ROOT = Path(__file__).resolve().parents[1]
HELD = ROOT / ".github/scripts/atomesh/pd_held_submit.sh"
HELPERS = ROOT / ".github/scripts/slurm_submit_helpers.sh"
WORKFLOW = ROOT / ".github/workflows/atomesh-benchmark.yaml"
TEMPLATE = ROOT / ".github/workflows/atomesh-benchmark-tmpl.yaml"

# ssh runs the remote command here, as the named host and without the
# caller's environment, as a login on a node would; gpool logs its calls.
FAKE_SSH = """
#!/usr/bin/env bash
while [[ "$1" == -* ]]; do
  if [[ "$1" == "-o" ]]; then shift 2; else shift; fi
done
host="$1"; shift
[[ " ${UNREACHABLE:-} " == *" ${host} "* ]] && exit 255
exec env -i PATH="${PATH}" FAKE_HOST="${host}" NODE_CALLS="${NODE_CALLS}" bash -c "$*"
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
           if [[ -s "${GPOOL_CALLS}.refusals" ]]; then
             left="$(cat "${GPOOL_CALLS}.refusals")"
             if (( left > 0 )); then echo "$((left - 1))" > "${GPOOL_CALLS}.refusals"; exit 3; fi
           fi
           exit 0 ;;
esac
"""
# What the stop path runs on a node: logged, never run. The tests' ssh runs
# its command on this host, where the real ones would reach other processes.
FAKE_NODE_TOOL = """
#!/usr/bin/env bash
echo "${FAKE_HOST:-local} $(basename "$0") $*" >> "${NODE_CALLS}"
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
    echo "worker ${FAKE_HOST} rank=${SPUR_TASK_OFFSET} peers=${SPUR_PEER_NODES} nodes=${SPUR_NODELIST} cell=${ATOMESH_CELL_ID} extra=${CELL_EXTRA} pid=$$ secret=${HF_TOKEN:-unset} token=${ATOMESH_RUN_TOKEN:+set}"
    [[ "${FAIL_RANK:-}" == "${SPUR_TASK_OFFSET}" ]] && exit 7
    if [[ -n "${WORKER_UNTIL_STOPPED:-}" ]]; then
      until grep -qs " pkill " "${NODE_CALLS}"; do sleep 0.05; done
    fi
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
        for name, body in (
            ("ssh", FAKE_SSH),
            ("ip", FAKE_IP),
            ("gpool", FAKE_GPOOL),
            ("pkill", FAKE_NODE_TOOL),
            ("docker", FAKE_NODE_TOOL),
            ("scancel", FAKE_NODE_TOOL),
        ):
            tool = self.bin / name
            tool.write_text(textwrap.dedent(body).lstrip())
            tool.chmod(0o755)
        self.job = self.tmp / "job.sh"
        self.job.write_text(textwrap.dedent(FAKE_JOB).lstrip())
        self.calls = self.tmp / "gpool.calls"
        self.calls.write_text("")
        self.node_calls = self.tmp / "node.calls"
        self.node_calls.write_text("")
        self.status = self.tmp / "gpool.status"
        self.status.write_text(
            "NODE  HOLD  HOLD ENDS  GPUs  STATUS\n"
            "g01   a     11-30 06:00+  0-7   free\n"
            "g02   a     11-30 06:00+  0-7   free\n"
        )

    def driver(self):
        return DRIVER.format(
            root=ROOT, job=self.job, tmp=self.tmp, helpers=HELPERS, held=HELD
        )

    def env(self, **env):
        return {
            **os.environ,
            "PATH": f"{self.bin}:{os.environ['PATH']}",
            "ATOMESH_GPOOL_BIN": str(self.bin / "gpool"),
            "GPOOL_CALLS": str(self.calls),
            "GPOOL_STATUS": str(self.status),
            "NODE_CALLS": str(self.node_calls),
            "ATOMESH_HELD_POLL_SECONDS": "0.2",
            **env,
        }

    def run_held(self, **env):
        return subprocess.run(
            ["bash", "-c", self.driver()],
            check=False,
            env=self.env(**env),
            text=True,
            capture_output=True,
            timeout=120,
        )

    def cancel_held(self, when, **env):
        """Start a cell, send TERM once `when()` holds; (rc, the driver's log)."""
        # To files: the workers outlive the submitter here and would keep a
        # pipe open (on a runner the job's process tree is killed).
        with open(self.tmp / "driver.log", "w") as log:
            proc = subprocess.Popen(
                ["bash", "-c", self.driver()],
                env=self.env(**env),
                stdout=log,
                stderr=log,
            )
            wait_until(when, "the cell to reach the point it is cancelled at")
            proc.send_signal(signal.SIGTERM)
            proc.wait(timeout=WAIT_S)
        # The cleanup the cancel detaches opens its log in the run directory
        # after the submitter is gone; a file created there while the test's
        # directory is removed fails the removal.
        wait_until(
            lambda: any((self.tmp / "logs").rglob("held-cleanup.log")),
            "the detached cleanup's log",
        )
        return proc.returncode, (self.tmp / "driver.log").read_text()

    def workers_started(self):
        return len(list((self.tmp / "logs").glob("slurm_job-*/held-rank-*.pid"))) == 2

    def gpool_calls(self):
        return [line.split()[0] for line in self.calls.read_text().splitlines()]

    def stop_calls(self):
        return self.node_calls.read_text().splitlines()

    def env_files(self):
        return sorted((self.tmp / "logs").glob("held-env-*.sh"))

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
        # Workers that ended by themselves leave nothing to stop.
        self.assertEqual(self.stop_calls(), [])

    def test_the_environment_file_is_gone_before_the_results_are_copied(self):
        result = self.run_held(HF_TOKEN="hf_secret", MY_API_KEY="k")
        self.assertIn("RESULT rc=0 state=COMPLETED", result.stdout, result.stderr)
        # The workers got the cell's settings and its run token, no credential.
        self.assertIn("extra=two words 'quoted'", result.stdout)
        self.assertIn("secret=unset token=set", result.stdout)
        # LOG_ROOT is copied into the uploaded results after the submit.
        self.assertEqual(self.env_files(), [])

    def test_a_failed_rank_fails_the_cell_and_the_lease_is_released(self):
        result = self.run_held(FAIL_RANK="1", WORKER_UNTIL_STOPPED="1")
        self.assertIn("RESULT rc=0 state=FAILED job_rc=7", result.stdout, result.stderr)
        self.assertEqual(self.gpool_calls()[-1], "release")
        self.assertEqual(self.env_files(), [])
        # The other rank is stopped: this job's containers by name, its worker
        # by the pid it wrote, and nothing else of the account's on the node.
        job_id = (self.tmp / "results/cell-a.slurm-job-id").read_text().strip()
        status = self.tmp / "logs" / f"slurm_job-{job_id}"
        calls = self.stop_calls()
        self.assertIn(f"pit2-p03-g01 docker rm -f atomesh-cell-a-{job_id}-0", calls)
        self.assertIn(
            f"pit2-p03-g01 pkill -TERM -F {status}/held-rank-0.pid -f -- --spur-worker",
            calls,
        )
        for call in calls:
            self.assertNotIn(" -u ", call)
        worker = result.stdout.split("[held:0] worker ")[1].splitlines()[0]
        pid = worker.split("pid=")[1].split()[0]
        self.assertEqual((status / "held-rank-0.pid").read_text().strip(), pid)

    def test_a_cancelled_cell_still_releases_its_lease(self):
        # The release is slow here, as when GPU memory lingers, and the
        # submitter is long dead by then: the cleanup must not die with it.
        gpool = self.bin / "gpool"
        gpool.write_text(gpool.read_text().replace("exit 0 ;;", "sleep 2; exit 0 ;;"))
        rc, log = self.cancel_held(
            self.workers_started,
            WORKER_UNTIL_STOPPED="1",
            # The runner kills what carries this when the job ends.
            RUNNER_TRACKING_ID="github_test",
        )
        self.assertEqual(rc, 143, log)
        # gpool logs the call first, then records its environment.
        release_env = Path(f"{self.calls}.release-env")
        wait_until(
            lambda: release_env.exists() and release_env.read_text(),
            "the lease's release",
        )
        self.assertEqual(self.gpool_calls()[-1], "release")
        self.assertIn("--note interrupted", self.calls.read_text().splitlines()[-1])
        released_with = release_env.read_text()
        self.assertEqual(released_with.strip(), "tracking=none")
        self.assertTrue(any(" pkill -TERM -F " in call for call in self.stop_calls()))
        self.assertEqual(self.env_files(), [])
        # The made-up job id never reaches the scheduler.
        self.assertFalse(any(" scancel " in call for call in self.stop_calls()))

    def test_a_cell_cancelled_while_its_release_is_refused_still_releases(self):
        # The workers are done and the pool refuses the release while GPU
        # memory frees: a cancel in the retry wait must not keep the lease,
        # and must not sit the wait out (the runner kills the step's process
        # tree some ten seconds after the cancel). The wait outlasts the bound
        # below, so sitting it out fails however loaded the host is.
        Path(f"{self.calls}.refusals").write_text("1\n")
        # The retry sleeps on the PATH's `sleep`: this one says when the wait
        # has begun, the window the cancel must land in. A cancel sent once
        # gpool logs the refused call lands while gpool still runs, before it.
        retry_s = str(int(2 * WAIT_S))
        sleeping = self.tmp / "retry.sleeping"
        sleep = self.bin / "sleep"
        sleep.write_text(
            "#!/usr/bin/env bash\n"
            f'[[ "$1" == {retry_s} ]] && touch "{sleeping}"\n'
            'exec /bin/sleep "$@"\n'
        )
        sleep.chmod(0o755)
        cancelled = []

        def refused():
            if sleeping.exists():
                cancelled.append(time.monotonic())
            return bool(cancelled)

        rc, log = self.cancel_held(refused, ATOMESH_HELD_RELEASE_RETRY_SECONDS=retry_s)
        self.assertEqual(rc, 143, log)
        self.assertLess(time.monotonic() - cancelled[0], WAIT_S, log)
        wait_until(
            lambda: self.gpool_calls().count("release") >= 2, "the second release"
        )
        calls = self.calls.read_text().splitlines()
        self.assertEqual(self.gpool_calls().count("release"), 2, calls)
        self.assertIn("--note interrupted", calls[-1])
        self.assertFalse(any(" scancel " in call for call in self.stop_calls()))

    def test_a_cell_cancelled_in_the_queue_withdraws_its_request(self):
        # gpool withdraws a waiting request when its acquire gets TERM. The
        # request is queued once its TERM trap is in, and not before. It
        # stays queued longer than the bound below.
        gpool = self.bin / "gpool"
        queued = Path(f"{self.calls}.queued")
        gpool.write_text(
            gpool.read_text().replace(
                "acquire) [[",
                'acquire) [[ "${GPOOL_QUEUE:-0}" == 1 ]] && '
                '{ trap "echo withdrawn >> ${GPOOL_CALLS}; exit 130" TERM; '
                f'touch "${{GPOOL_CALLS}}.queued"; sleep {int(2 * WAIT_S)} & wait; }}'
                "\n           [[",
            )
        )
        cancelled = []

        def queued_now():
            if queued.exists():
                cancelled.append(time.monotonic())
            return bool(cancelled)

        rc, log = self.cancel_held(queued_now, GPOOL_QUEUE="1")
        self.assertEqual(rc, 143, log)
        self.assertLess(time.monotonic() - cancelled[0], WAIT_S, log)
        wait_until(lambda: "withdrawn" in self.gpool_calls(), "the withdrawal")
        self.assertEqual(self.gpool_calls(), ["status", "acquire", "withdrawn"])
        self.assertEqual(self.stop_calls(), [])

    def test_busy_gpus_stop_the_cell_before_any_worker(self):
        result = self.run_held(BUSY="pit2-p03-g02")
        self.assertIn("state=FAILED", result.stdout, result.stderr)
        self.assertNotIn("worker pit2-p03", result.stdout)
        self.assertEqual(self.gpool_calls()[-1], "release")
        self.assertEqual(self.stop_calls(), [])
        self.assertEqual(self.env_files(), [])

    def test_no_lease_no_run(self):
        result = self.run_held(GPOOL_REFUSE="1")
        self.assertIn("RESULT rc=1", result.stdout, result.stderr)
        self.assertNotIn("preflight", result.stdout)
        # A cell that started nothing stops nothing on the nodes.
        self.assertEqual(self.stop_calls(), [])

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
