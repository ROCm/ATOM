# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU tests for the fork GPU gate and isolated launcher."""

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import yaml
from github_job_conditions import evaluate

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".github/scripts"))

from ci_gate import fork_gpu as gate
from ci_gate.decide import ChangedPaths


class Policy(unittest.TestCase):
    def setUp(self):
        self.gh = Mock(repo="org/project")
        self.pr = Mock(
            number=12,
            draft=False,
            review_decision="APPROVED",
            head_sha="head",
            changed=ChangedPaths(("tests/a.py",), True),
        )
        self.statuses = []
        self.gh.rest_pages.return_value = self.statuses
        self.merge = {"sha": "merge", "parents": [{"sha": "base"}, {"sha": "head"}]}
        self.gh.rest_optional.return_value = self.merge
        self.gh.rest.return_value = {"base": {"sha": "base"}, "head": {"sha": "head"}}

    def decide(self, retry=False):
        return gate.decide(self.gh, self.pr, ["tests/*.py"], "run", retry)

    def test_current_approval(self):
        self.assertEqual(self.decide(), "merge")
        self.pr.labels = {"ci:atom"}
        for decision in ("CHANGES_REQUESTED", "REVIEW_REQUIRED", ""):
            self.pr.review_decision = decision
            self.assertIsNone(self.decide())

    def test_recheck(self):
        jobs = yaml.safe_load(gate.WORKFLOW.read_text())["jobs"]
        values = {"github.token": "test"}
        ctx = Mock()
        ctx.lookup.side_effect = values.__getitem__
        for key, value in (("number", "12"), ("head", "head"), ("merge", "merge")):
            values[f"steps.check.outputs.{key}"] = value
        for key, expr in jobs["fork-policy"]["outputs"].items():
            values[f"needs.fork-policy.outputs.{key}"] = evaluate(expr, ctx)
        url = "https://github.com/org/project/actions/runs/1"
        self.statuses.append({"context": gate.CONTEXT, "target_url": url})
        for job, result in (
            ("gpu-unit-tests", None),
            ("report", "success"),
            ("report", "failure"),
        ):
            steps = jobs[job]["steps"]
            step = next(s for s in steps if "RECHECK_PR" in s.get("env", {}))
            values["needs.gpu-unit-tests.result"] = result
            env = {k: evaluate(v, ctx) for k, v in step["env"].items()}
            env.update(
                GITHUB_REPOSITORY=self.gh.repo,
                GITHUB_SERVER_URL="https://github.com",
                GITHUB_RUN_ID="1",
            )
            with (
                patch.dict(os.environ, env),
                patch.object(gate, "GitHub", return_value=self.gh),
                patch.object(gate, "eligible", return_value=self.pr) as eligible,
            ):
                self.gh.rest.reset_mock()
                for head, decision, draft in (
                    ("new", "APPROVED", False),
                    ("head", "REVIEW_REQUIRED", False),
                    ("head", "APPROVED", True),
                ):
                    self.pr.head_sha, self.pr.review_decision, self.pr.draft = (
                        head,
                        decision,
                        draft,
                    )
                    with self.assertRaises(SystemExit):
                        gate.main()
                self.gh.rest.assert_not_called()
                self.pr.draft = False
                gate.main()
                eligible.assert_called_with(self.gh, 12)
                if result is None:
                    self.gh.rest.assert_not_called()
                    continue
                call = self.gh.rest.call_args
                self.assertEqual(call.args, ("POST", "repos/org/project/statuses/head"))
                self.assertEqual(call.kwargs["body"]["state"], result)
                self.assertIn("on merge merge:", call.kwargs["body"]["description"])

    def test_paths_draft_and_stale_merge(self):
        self.pr.changed = ChangedPaths(("README.md",), True)
        self.assertIsNone(self.decide())
        self.assertEqual(self.gh.rest.call_args.kwargs["body"]["state"], "success")
        self.pr.changed = ChangedPaths((), False)
        self.pr.draft = True
        self.assertIsNone(self.decide())
        self.assertIn("draft", self.gh.rest.call_args.kwargs["body"]["description"])
        self.pr.draft = False
        for parent in self.merge["parents"]:
            with self.subTest(parent=parent["sha"]), patch.dict(parent, sha="stale"):
                self.assertIsNone(self.decide())
                self.assertEqual(
                    self.gh.rest.call_args.kwargs["body"]["state"], "error"
                )

        self.gh.rest.reset_mock()
        self.gh.rest.return_value["head"]["sha"] = "new"
        self.assertIsNone(self.decide())
        self.gh.rest.assert_called_once_with("GET", "repos/org/project/pulls/12")

    def test_finished_head_and_retry_ownership(self):
        for state in ("success", "failure"):
            self.statuses[:] = [
                {
                    "context": gate.CONTEXT,
                    "state": state,
                    "target_url": "other",
                    "description": "done",
                }
            ]
            self.gh.rest.reset_mock()
            self.assertIsNone(self.decide())
            self.assertIsNone(self.decide(retry=True))
            gate.report(self.gh, "head", "run", "merge", "success")
            self.gh.rest.assert_not_called()
            self.statuses[0]["target_url"] = "run"
            self.assertEqual(self.decide(retry=True), "merge")
            gate.report(self.gh, "head", "run", "merge", "failure")
            self.assertEqual(self.gh.rest.call_args.kwargs["body"]["state"], "failure")


class Workflow(unittest.TestCase):
    def setUp(self):
        self.workflow = yaml.safe_load(gate.WORKFLOW.read_text())
        self.jobs = self.workflow["jobs"]
        self.job = self.jobs["gpu-unit-tests"]

    def test_scheduled_handoff(self):
        jobs = yaml.safe_load(
            (ROOT / ".github/workflows/ci-evaluator.yaml").read_text()
        )["jobs"]
        caller = jobs["reconcile-fork-gpu"]
        self.assertTrue(caller["uses"].endswith("/" + gate.WORKFLOW.name))
        policy = self.jobs["fork-policy"]
        for writer in (caller, policy, self.jobs["report"]):
            self.assertEqual(writer["permissions"]["statuses"], "write")
        self.assertNotIn("write", self.job["permissions"].values())
        check = next(s for s in policy["steps"] if s.get("id") == "check")
        context = Mock()
        values = {"inputs.pr": ""}
        context.lookup.side_effect = values.get
        for event, number, expected in (
            ("workflow_dispatch", "7", False),
            ("schedule", "", False),
            ("schedule", "7", True),
        ):
            values["github.event_name"] = event
            values["steps.resolve.outputs.gpu_pr"] = number
            values["needs.resolve.outputs.gpu_pr"] = evaluate(
                jobs["resolve"]["outputs"]["gpu_pr"], context
            )
            self.assertIs(evaluate(caller["if"], context), expected)
        values["inputs.gpu_pr"] = evaluate(caller["with"]["gpu_pr"], context)
        self.assertIs(evaluate(policy["if"], context), True)
        env = {
            "GPU_PR": evaluate(check["env"]["GPU_PR"], context),
            "GITHUB_EVENT_NAME": "schedule",
            "GITHUB_EVENT_PATH": os.devnull,
            "GITHUB_RUN_ID": "1",
            "GITHUB_REPOSITORY": "org/project",
            "GH_TOKEN": "test",
            "GITHUB_SERVER_URL": "https://github.com",
        }
        with (
            patch.dict(os.environ, env),
            patch.object(gate, "eligible", return_value=None) as eligible,
        ):
            gate.main()
            self.assertEqual(eligible.call_args.args[1], 7)

    def test_fork_boundary(self):
        relay = yaml.safe_load(
            (ROOT / ".github/workflows/ci-review-relay.yaml").read_text()
        )
        self.assertIn(relay["name"], self.workflow[True]["workflow_run"]["workflows"])
        self.assertNotIn("write", self.job["permissions"].values())
        for job in self.jobs.values():
            for step in job["steps"]:
                if step.get("uses", "").startswith("actions/checkout@"):
                    self.assertIs(step["with"]["persist-credentials"], False)
                if "env.FORK_MERGE == ''" not in step.get("if", ""):
                    self.assertFalse(
                        set(re.findall(r"secrets[.](\w+)", str(step)))
                        - {"GITHUB_TOKEN"}
                    )
        steps = self.job["steps"]
        verify = next(
            i for i, s in enumerate(steps) if "RECHECK_PR" in s.get("env", {})
        )
        self.assertIn("ci_gate.fork_gpu", steps[verify]["run"])
        self.assertLess(
            verify,
            next(i for i, s in enumerate(steps) if "--no-index" in s.get("run", "")),
        )
        disconnect = next(s for s in steps if "network disconnect" in s.get("run", ""))
        checkout = next(
            s
            for s in steps
            if s.get("with", {}).get("path", "").startswith("candidate-")
        )
        install = next(s for s in steps if "--no-index" in s.get("run", ""))
        for merge in ("", "merge"):
            ctx = Mock()
            ctx.lookup.side_effect = {
                "env.FORK_MERGE": merge,
                "github.workflow_sha": "trusted",
                "github.sha": "event",
                "needs.fork-policy.outputs.head": "head",
                "needs.fork-policy.outputs.merge": merge,
            }.__getitem__
            for name in ("fork-policy", "gpu-unit-tests", "report"):
                refs = [
                    evaluate(s["with"]["ref"], ctx)
                    for s in self.jobs[name]["steps"]
                    if s.get("uses", "").startswith("actions/checkout@")
                ]
                host = "trusted" if merge else "event"
                expected = (
                    [host, host, merge] if name == "gpu-unit-tests" else ["trusted"]
                )
                self.assertEqual(refs, expected, name)
            for step in (disconnect, checkout, steps[verify], install):
                self.assertIs(evaluate(step["if"], ctx), bool(merge))
        self.assertRegex(
            self.job["if"],
            r"github.event_name == 'pull_request'\s*&&\s*github.event.pull_request.head.repo.id == github.event.repository.id",
        )

    def test_disconnect_must_leave_no_network(self):
        setup = next(
            s for s in self.job["steps"] if "network disconnect" in s.get("run", "")
        )
        stub = """
docker() {
  case "$*" in
    "exec test bash "*) return 0 ;;
    "network disconnect bridge test") echo disconnected ;;
    "inspect -f {{len .NetworkSettings.Networks}} test") echo "$NETWORKS" ;;
    *) exit 99 ;;
  esac
}
"""
        for count in ("0", "1", "unknown"):
            result = subprocess.run(
                ["bash", "-eo", "pipefail", "-c", stub + setup["run"]],
                env={
                    "PATH": os.environ["PATH"],
                    "CONTAINER_NAME": "test",
                    "NETWORKS": count,
                },
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertIn("disconnected", result.stdout)
            self.assertEqual(result.returncode == 0, count == "0", result.stderr)

    def test_device_allocation(self):
        action = yaml.safe_load(
            (ROOT / ".github/actions/setup-gpu-container/action.yml").read_text()
        )
        self.assertIn("inputs.isolated", action["runs"]["steps"][0]["env"]["ISOLATED"])
        self.assertEqual(action["inputs"]["isolated"]["default"], "false")
        self.assertIs(action["inputs"]["isolated"]["required"], False)
        script = action["runs"]["steps"][0]["run"]
        start = script.index('if [ -f "/etc/podinfo/gha-render-devices" ]')
        choose = script[start : script.index('MODEL_HOST_ROOT=""', start)].replace(
            "/etc/podinfo/gha-render-devices", "allocation"
        )
        launch = script[script.index('IMAGE_TAG="') :]
        setup = next(
            s
            for s in self.job["steps"]
            if s.get("uses", "").endswith("/setup-gpu-container")
        )
        context = Mock()
        stub = """
docker() { printf '%s\\0' "$@"; }
getent() { echo render:x:777:; }
"""
        with tempfile.TemporaryDirectory() as d:
            for merge, devices in (
                ("", None),
                ("sha", None),
                ("sha", "--device /dev/dri/renderD131"),
                ("sha", ""),
            ):
                values = {"needs.fork-policy.outputs.merge": merge}
                context.lookup.side_effect = values.__getitem__
                values["env.FORK_MERGE"] = evaluate(
                    self.job["env"]["FORK_MERGE"], context
                )
                isolated = evaluate(setup["with"]["isolated"], context)
                self.assertIs(isolated, bool(merge))
                if devices is not None:
                    (Path(d) / "allocation").write_text(devices)
                result = subprocess.run(
                    ["bash", "-eo", "pipefail", "-c", stub + choose + launch],
                    cwd=d,
                    check=False,
                    capture_output=True,
                    text=True,
                    env={
                        "PATH": os.environ["PATH"],
                        "ENV_FILE": "/dev/null",
                        "ISOLATED": str(isolated).lower(),
                        "RUNNER_LABEL": "linux-atom-do-mi350x-8",
                        "CONTAINER_NAME": "test",
                        "ATOM_BASE_IMAGE": "test-image",
                    },
                )
                if devices == "":
                    self.assertNotEqual(result.returncode, 0)
                    self.assertNotIn("run -d", result.stdout)
                    continue
                self.assertEqual(result.returncode, 0, result.stderr)
                args = result.stdout.splitlines()[-1].rstrip("\0").split("\0")
                if not merge:
                    self.assertIn("-v", args)
                    self.assertIn("--ipc=host", args)
                    continue
                self.assertEqual(
                    args,
                    [
                        "run",
                        "-d",
                        "--pull",
                        "always",
                        "--device=/dev/kfd",
                        *(devices or "--device /dev/dri").split(),
                        "--group-add",
                        "video",
                        "--group-add",
                        "777",
                        "--security-opt=no-new-privileges",
                        "--shm-size=64g",
                        "-w",
                        "/workspace",
                        "--name",
                        "test",
                        "test-image",
                        "sleep",
                        "infinity",
                    ],
                )

    def test_both_suite_exit_codes_reach_the_job(self):
        step = next(
            s
            for s in self.job["steps"]
            if s.get("name") == "Run GPU and compile-only unit tests"
        )
        mock = """
cat() { if [[ "$1" == /proc/sys/kernel/random/uuid ]]; then echo test-marker; else command cat "$@"; fi; }
docker() {
  case "$*" in
    *"$EXPECTED/run_gpu_unit_tests.sh"*) echo GPU; return "$GPU_RC" ;;
    *"$EXPECTED/run_compile_only_unit_tests.sh"*) echo COMPILE; return "$COMPILE_RC" ;;
    *) exit 99 ;;
  esac
}
"""
        with tempfile.TemporaryDirectory() as d:
            for merge, gpu, compile_only in [
                (m, g, c) for m in ("", "merge") for g in (0, 1) for c in (0, 1)
            ]:
                result = subprocess.run(
                    ["bash", "-ec", mock + step["run"]],
                    cwd=d,
                    check=False,
                    capture_output=True,
                    text=True,
                    env={
                        "PATH": os.environ["PATH"],
                        "FORK_MERGE": merge,
                        "EXPECTED": ".github/scripts",
                        "CONTAINER_NAME": "test",
                        "GPU_RC": str(gpu),
                        "COMPILE_RC": str(compile_only),
                    },
                )
                lines = result.stdout.splitlines()
                if merge:
                    self.assertEqual(lines[0], "::stop-commands::test-marker")
                    self.assertEqual(lines[-1], "::test-marker::")
                else:
                    self.assertNotIn("::stop-commands::", result.stdout)
                self.assertIn("GPU", result.stdout.splitlines())
                self.assertIn("COMPILE", result.stdout.splitlines())
                self.assertEqual(
                    result.returncode, int(bool(gpu or compile_only)), result.stderr
                )

    def test_fork_staging_and_install(self):
        steps = self.job["steps"]

        def find(name):
            return next(i for i, s in enumerate(steps) if s.get("name") == name)

        stage = find("Stage trusted sources without mounting the host")
        deps = find("Install ATOM and the test dependencies")
        disconnect = find("Remove trusted install and disconnect the fork container")
        verify = find("Recheck approval after queueing and dependency setup")
        install = find("Install the approved candidate offline")
        suites = find("Run GPU and compile-only unit tests")
        order = [stage, deps, disconnect, verify, install, suites]
        self.assertEqual(order, sorted(order))
        self.assertEqual(steps[stage]["if"], "env.FORK_MERGE != ''")
        stub = r"""
cat() { if [[ "$1" == /proc/sys/kernel/random/uuid ]]; then echo marker; else command cat "$@"; fi; }
docker() {
  case "$*" in
    "cp - test:/workspace") tar -xf - -C workspace ;;
    "exec test bash -ec "*"pip uninstall -y atom"*)
      [[ "$*" == *"find /workspace -mindepth 1 -delete"* ]] || exit 96
      find workspace -mindepth 1 -delete ;;
    "network disconnect bridge test") return 0 ;;
    "inspect -f {{len .NetworkSettings.Networks}} test") echo 0 ;;
    "exec test bash -ec "*"pip install --no-index --no-deps --no-build-isolation"*)
      echo candidate-output
      [[ "$INSTALL_RC" == 0 ]] || return "$INSTALL_RC"
      test ! -e workspace/.github/removed
      grep -qx candidate workspace/source
      test ! -e workspace/untracked
      echo installed > ready ;;
    "exec "*" test bash -lc cd /workspace && bash .github/scripts/"*)
      test -f ready
      local command="${!#}"
      grep -qx candidate "workspace/${command##* }" ;;
    *) echo "Unexpected Docker command: $*" >&2; exit 98 ;;
  esac
}
"""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            env = {
                "PATH": os.environ["PATH"],
                "HOME": d,
                "CONTAINER_NAME": "test",
                "GITHUB_RUN_ID": "1",
                "GITHUB_RUN_ATTEMPT": "2",
            }

            def run(index, rc=0):
                result = subprocess.run(
                    ["bash", "-eo", "pipefail", "-c", stub + steps[index]["run"]],
                    cwd=d,
                    env={**env, "INSTALL_RC": str(rc)},
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, rc, result.stderr)
                if index == install:
                    self.assertEqual(
                        result.stdout.splitlines(),
                        ["::stop-commands::marker", "candidate-output", "::marker::"],
                    )

            (root / "workspace").mkdir()
            candidate = root / "candidate-1-2"
            for tree, value in ((root, "trusted"), (candidate, "candidate")):
                scripts = tree / ".github/scripts"
                scripts.mkdir(parents=True)
                for name in ("run_gpu_unit_tests.sh", "run_compile_only_unit_tests.sh"):
                    (scripts / name).write_text(value)
                if tree == root:
                    (tree / ".github/removed").write_text("trusted-only")
                (tree / "source").write_text(value)
                subprocess.run(["git", "init", "-q"], cwd=tree, env=env, check=True)
                subprocess.run(
                    ["git", "add", "source", ".github"], cwd=tree, env=env, check=True
                )
                (tree / "untracked").touch()
            subprocess.run(
                [
                    "git",
                    "-c",
                    "user.name=Fixture",
                    "-c",
                    "user.email=test@example.org",
                    "commit",
                    "-qm",
                    "fixture",
                ],
                cwd=candidate,
                env=env,
                check=True,
            )
            env["FORK_MERGE"] = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=candidate, env=env, text=True
            ).strip()
            run(stage)
            self.assertEqual((root / "workspace/source").read_text(), "trusted")
            self.assertFalse((root / "workspace/untracked").exists())
            self.assertFalse((root / "workspace/.git").exists())
            removed = root / "workspace/.github/removed"
            self.assertTrue(removed.is_file())
            run(disconnect)
            self.assertFalse(removed.exists())
            run(install, rc=7)
            self.assertFalse((root / "ready").exists())
            run(install)
            self.assertTrue((root / "ready").exists())
            run(suites)

    def test_cleanup_scope(self):
        step = next(s for s in self.job["steps"] if s.get("name") == "Clean up")
        self.assertEqual(step["if"], "always()")
        stub = """
docker() { echo "docker $*"; return 1; }
rm() { echo "rm $*"; }
RUNNER_TEMP='runner temp'
GITHUB_WORKSPACE='work tree'
GITHUB_RUN_ID=42
GITHUB_RUN_ATTEMPT=3
CONTAINER_NAME=test
"""
        scratch = "runner temp/atom-gpu.12345678"
        for merge, wheel, remove in (
            ("sha", scratch, True),
            ("", scratch, True),
            ("sha", "other/atom-gpu.12345678", False),
            ("", scratch + "9", False),
            ("", "", False),
        ):
            with self.subTest(merge=merge, wheel=wheel):
                result = subprocess.run(
                    ["bash", "-euc", stub + step["run"]],
                    env=dict(os.environ, FORK_MERGE=merge, AITER_WHL_DIR=wheel),
                    check=True,
                    capture_output=True,
                    text=True,
                )
                expected = ["docker rm -fv test"]
                if remove:
                    expected.append(f"rm -rf -- {scratch}")
                if merge:
                    expected.append("rm -rf -- work tree/candidate-42-3")
                self.assertEqual(result.stdout.splitlines(), expected)

    def test_transfer_ignores_export_attributes(self):
        import tarfile

        script = next(
            step["run"]
            for step in self.job["steps"]
            if "--no-index" in step.get("run", "")
        )
        transfer = next(
            line.strip() for line in script.splitlines() if "git ls-files" in line
        )
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / ".gitattributes").write_text(
                "test_missing.py export-ignore\n*.txt export-subst\n"
            )
            (root / "test_missing.py").write_text("assert False")
            (root / "a b.txt").write_text("$Format:%H$")
            env = {"PATH": os.environ["PATH"], "HOME": d}
            subprocess.run(["git", "init", "-q"], cwd=d, check=True, env=env)
            subprocess.run(["git", "add", "."], cwd=d, check=True, env=env)
            (root / "untracked").touch()
            with (root / "out.tar").open("wb") as stream:
                subprocess.run(
                    ["bash", "-eo", "pipefail", "-c", transfer],
                    cwd=d,
                    stdout=stream,
                    env=env,
                    check=True,
                )
            with tarfile.open(root / "out.tar") as archive:
                self.assertEqual(
                    set(archive.getnames()),
                    {".gitattributes", "test_missing.py", "a b.txt"},
                )
                self.assertEqual(archive.extractfile("a b.txt").read(), b"$Format:%H$")
