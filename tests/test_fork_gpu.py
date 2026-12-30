"""CPU regression tests for the fork GPU workflow and its hosted policy."""

import importlib.util
import io
import json
import os
import runpy
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError

import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "fork_gpu", ROOT / ".github/scripts/fork_gpu.py"
)
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)
decide = policy.decide
still_approved = policy.still_approved


class ForkGPU(unittest.TestCase):
    def setUp(self):
        self.pr = {
            "state": "open",
            "draft": False,
            "changed_files": 1,
            "head": {"sha": "h", "repo": {"id": 2, "fork": True}},
            "base": {"sha": "b", "ref": "main", "repo": {"id": 1}},
        }
        self.files = [{"filename": "atom/config.py"}]
        self.reviews = [
            {"user": {"login": "reviewer"}, "state": "APPROVED", "commit_id": "h"}
        ]
        self.permissions = {"maintain": True}
        self.merge = {"sha": "m", "parents": [{"sha": "b"}, {"sha": "h"}]}

    def get(self, path, pages=False):
        if path == "collaborators/outsider/permission":
            raise HTTPError(path, 404, "Not Found", {}, None)
        return {
            "pulls/1": self.pr,
            "pulls/1/files?per_page=100": self.files,
            "pulls/1/reviews?per_page=100": self.reviews,
            "collaborators/reviewer/permission": {
                "user": {"permissions": self.permissions}
            },
            "commits/refs/pull/1/merge": self.merge,
        }[path]

    def check(self, recheck=False):
        get = self.get
        if recheck:
            return still_approved(1, "h", get)
        return decide(1, get)

    def test_pr_eligibility(self):
        self.pr["base"]["ref"] = "release"
        self.assertEqual(self.check(), {})
        self.assertFalse(self.check(recheck=True))
        self.pr["base"]["ref"] = "main"
        self.pr["state"] = "closed"
        self.assertEqual(self.check(), {})
        self.pr["state"] = "open"
        self.pr["draft"] = True
        self.assertEqual(self.check()["state"], "wait")
        self.pr["draft"] = False
        self.pr["head"]["repo"]["fork"] = False
        self.assertEqual(self.check(), {})
        self.pr["head"]["repo"] = None
        self.assertEqual(self.check(), {})

    def test_exact_paths_and_lookup_failures(self):
        self.assertTrue(policy.relevant([{"filename": "pyproject.toml"}]))
        self.assertFalse(
            policy.relevant(
                [{"filename": "pyproject.toml.bak"}, {"filename": "atomrl/file.py"}]
            )
        )
        self.reviews.insert(0, {"state": "APPROVED", "user": None, "commit_id": "h"})
        self.assertTrue(self.check(recheck=True))
        for code in (403, 500):
            with (
                HTTPError("url", code, "error", {}, None) as error,
                self.assertRaises(HTTPError),
            ):
                policy.approved(self.reviews, "h", Mock(side_effect=error))

    def test_paged_api_and_script_entry(self):
        prefix = "https://api.github.com/repos/ROCm/ATOM/"
        url = "https://github.com/ROCm/ATOM/actions/runs/42"
        files = "pulls/1/files?per_page=100&page="
        reviews = "pulls/1/reviews?per_page=100&page="
        statuses = "commits/h/statuses?per_page=100&page="
        self.pr["changed_files"] = 101
        responses = {
            files + "1": [{"filename": f"docs/{i}.md"} for i in range(100)],
            files + "2": self.files,
            reviews + "1": self.reviews + [{"user": None, "state": "COMMENTED"}] * 99,
            reviews + "2": [{**self.reviews[0], "state": "CHANGES_REQUESTED"}],
            statuses + "1": [{"context": "Other"}] * 100,
            statuses + "2": [{"context": "Fork GPU unit tests", "target_url": url}],
        }
        calls = []

        def respond(request, timeout):
            self.assertEqual(request.get_header("Authorization"), "Bearer fixture")
            self.assertTrue(request.full_url.startswith(prefix))
            path = request.full_url[len(prefix) :]
            calls.append(path)
            data = responses[path] if path in responses else self.get(path)
            return io.BytesIO(json.dumps(data).encode())

        env = {
            "GITHUB_API_URL": "https://api.github.com",
            "GITHUB_REPOSITORY": "ROCm/ATOM",
            "GH_TOKEN": "fixture",
            "GITHUB_SERVER_URL": "https://github.com",
            "GITHUB_RUN_ID": "42",
            "HEAD_SHA": "h",
            "MERGE_SHA": "m",
            "RESULT": "success",
        }
        with (
            patch.dict(os.environ, env),
            patch("urllib.request.urlopen", side_effect=respond),
        ):
            self.assertEqual(policy.decide(1)["state"], "wait")
            self.assertFalse(policy.still_approved(1, "h"))
            self.assertEqual(calls.count(reviews + "2"), 2)
            self.assertIn(files + "2", calls)
            responses[reviews + "2"] = []
            with tempfile.TemporaryDirectory() as d:
                event = Path(d) / "event"
                event.write_text('{"number":1}')
                output = Path(d) / "output"
                with (
                    patch.dict(
                        os.environ,
                        GITHUB_EVENT_PATH=str(event),
                        GITHUB_OUTPUT=str(output),
                    ),
                    patch("sys.argv", [str(spec.origin)]),
                ):
                    runpy.run_path(spec.origin, run_name="__main__")
                self.assertEqual(
                    set(output.read_text().splitlines()),
                    {"number=1", "head=h", "state=run", "merge=m"},
                )
            with (
                patch("sys.argv", [str(spec.origin), "--report"]),
                patch("subprocess.run") as post,
            ):
                runpy.run_path(spec.origin, run_name="__main__")
                self.assertEqual(calls[-2:], [statuses + "1", statuses + "2"])
                post.assert_called_once()
                self.assertIn("state=success", post.call_args.args[0])

    def test_ordered_reviews(self):
        self.permissions = {"admin": True}
        self.reviews.append({**self.reviews[0], "state": "COMMENTED"})
        self.assertEqual(self.check()["state"], "run")
        self.reviews.append({**self.reviews[0], "state": "CHANGES_REQUESTED"})
        self.assertEqual(self.check()["state"], "wait")
        self.assertFalse(self.check(recheck=True))

    def test_moving_head_and_stale_base(self):
        def moving(path, pages=False):
            result = self.get(path, pages)
            if path.startswith("commits/"):
                self.pr["head"]["sha"] = "other"
            return result

        self.merge["parents"][0]["sha"] = "old"
        with self.assertRaisesRegex(ValueError, "Stale"):
            self.check()
        self.merge["parents"][0]["sha"] = "b"
        with self.assertRaisesRegex(ValueError, "changed"):
            decide(1, moving)

    def test_recheck_entry_exit_status(self):
        env = {"RECHECK_PR": "42", "HEAD_SHA": "approved-head"}
        for valid in (True, False):
            with (
                self.subTest(valid=valid),
                patch.dict(os.environ, env),
                patch.object(policy, "still_approved", return_value=valid) as verify,
                self.assertRaises(SystemExit) as stopped,
            ):
                policy.main()
            verify.assert_called_once_with(42, "approved-head")
            if valid:
                self.assertEqual(stopped.exception.code, 0)
            else:
                self.assertNotIn(stopped.exception.code, (None, 0))

    def test_relay_entry(self):
        with tempfile.TemporaryDirectory() as d:
            event = Path(d) / "event"
            output = Path(d) / "output"
            env = {"GITHUB_EVENT_PATH": str(event), "GITHUB_OUTPUT": str(output)}
            with patch.dict(os.environ, env), patch.object(policy, "api", self.get):
                run = {
                    "display_title": "review-relay #1",
                    "event": "pull_request_review",
                }
                for bad in (
                    {"event": "push"},
                    {"display_title": "review-relay #01"},
                    {"display_title": "review-relay #1x"},
                ):
                    event.write_text(json.dumps({"workflow_run": {**run, **bad}}))
                    with self.assertRaises(SystemExit):
                        policy.main()
                    self.assertFalse(output.exists())
                event.write_text(json.dumps({"workflow_run": run}))
                policy.main()
                self.assertEqual(
                    set(output.read_text().splitlines()),
                    {"head=h", "state=run", "merge=m", "number=1"},
                )

    def test_missing_collaborator_does_not_hide_maintainer(self):
        self.reviews.insert(0, {**self.reviews[0], "user": {"login": "outsider"}})
        self.assertTrue(self.check(recheck=True))
        self.reviews.pop()
        self.assertEqual(self.check()["state"], "wait")

    def test_recheck_after_queue(self):
        self.assertTrue(self.check(recheck=True))
        self.reviews[0]["state"] = "DISMISSED"
        self.assertFalse(self.check(recheck=True))

    def test_recheck_new_head(self):
        self.pr["head"]["sha"] = "other"
        self.assertFalse(self.check(recheck=True))

    def test_recheck_advanced_base(self):
        self.pr["base"]["sha"] = "new"
        self.assertTrue(self.check(recheck=True))

    def test_recheck_closed_or_draft(self):
        self.pr["draft"] = True
        self.assertFalse(self.check(recheck=True))
        self.pr.update(state="closed", draft=False)
        self.assertFalse(self.check(recheck=True))

    def test_maintainer(self):
        self.assertEqual(self.check()["merge"], "m")

    def test_write_is_not_maintain(self):
        self.permissions = {"push": True}
        self.assertEqual(self.check()["state"], "wait")

    def test_old_head(self):
        self.reviews[0]["commit_id"] = "old"
        self.assertEqual(self.check()["state"], "wait")

    def test_withdrawn(self):
        self.reviews[0]["state"] = "DISMISSED"
        self.assertEqual(self.check()["state"], "wait")

    def test_unapproved(self):
        self.reviews.clear()
        self.assertEqual(self.check()["state"], "wait")

    def test_docs_and_rename(self):
        self.files[0]["filename"] = "docs/example.md"
        self.assertEqual(self.check()["state"], "skip")
        self.files[0]["previous_filename"] = "tests/test_example.py"
        self.assertEqual(self.check()["state"], "run")

    def test_internal(self):
        self.pr["head"]["repo"]["id"] = 1
        self.assertEqual(self.check(), {})

    def test_stale_merge(self):
        self.merge["parents"][1]["sha"] = "other"
        with self.assertRaises(ValueError):
            self.check()

    def test_truncated_files(self):
        self.pr["changed_files"] = 2
        with self.assertRaises(ValueError):
            self.check()


class Workflow(unittest.TestCase):
    def setUp(self):
        workflow = Path(".github/workflows/atom-gpu-unit-test.yaml")
        self.jobs = yaml.safe_load(workflow.read_text())["jobs"]
        self.job = self.jobs["gpu-unit-tests"]

    def test_fork_cannot_use_direct_pr_path(self):
        self.assertEqual(
            self.job["if"],
            "!cancelled() && needs.authorize.result == 'success' && ((needs.fork-policy.result == 'success' && needs.fork-policy.outputs.merge != '') ||\n (needs.fork-policy.result == 'skipped' &&\n  (github.event_name == 'push' || github.event_name == 'workflow_dispatch' ||\n   (github.event_name == 'pull_request' && github.event.pull_request.head.repo.id == github.event.repository.id))))",
        )
        self.assertEqual(
            self.jobs["fork-policy"]["if"],
            "github.event_name == 'workflow_run' || (github.event_name == 'pull_request_target' && github.event.pull_request.head.repo.fork)",
        )

    def test_fork_identity_from_decision_to_status(self):
        policy_job = self.jobs["fork-policy"]
        self.assertEqual(
            policy_job["outputs"],
            {
                "head": "${{ steps.check.outputs.head }}",
                "merge": "${{ steps.check.outputs.merge }}",
                "number": "${{ steps.check.outputs.number }}",
            },
        )
        decision = next(
            step for step in policy_job["steps"] if step.get("id") == "check"
        )
        self.assertEqual(decision["env"]["GH_TOKEN"], "${{ github.token }}")
        self.assertEqual(decision["run"], "python3 .github/scripts/fork_gpu.py")
        initial = policy_job["steps"][-1]
        self.assertEqual(initial["env"]["GH_TOKEN"], "${{ github.token }}")
        self.assertEqual(initial["env"]["HEAD_SHA"], "${{ steps.check.outputs.head }}")
        self.assertEqual(initial["env"]["DECISION"], "${{ steps.check.outputs.state }}")
        self.assertIn('context="Fork GPU unit tests"', initial["run"])
        self.assertIn("statuses/$HEAD_SHA", initial["run"])

        head = "${{ needs.fork-policy.outputs.head }}"
        merge = "${{ needs.fork-policy.outputs.merge }}"
        self.assertEqual(self.job["env"]["FORK_MERGE"], merge)
        self.assertEqual(self.job["needs"], ["authorize", "fork-policy"])
        checkouts = [
            step
            for step in self.job["steps"]
            if step.get("uses", "").startswith("actions/checkout@")
        ]
        trusted = "${{ env.FORK_MERGE && github.workflow_sha || github.sha }}"
        self.assertEqual(
            [s["with"]["ref"] for s in checkouts], [trusted, trusted, merge]
        )
        self.assertTrue(
            all(s["with"]["persist-credentials"] is False for s in checkouts)
        )
        self.assertEqual(checkouts[-1]["if"], "env.FORK_MERGE != ''")
        self.assertEqual(
            checkouts[-1]["with"]["path"],
            "candidate-${{ github.run_id }}-${{ github.run_attempt }}",
        )
        report = self.jobs["report"]
        self.assertEqual(report["needs"], ["fork-policy", "gpu-unit-tests"])
        self.assertEqual(
            report["if"], "always() && needs.fork-policy.outputs.merge != ''"
        )
        self.assertEqual(
            report["steps"][-1]["env"],
            {
                "HEAD_SHA": head,
                "MERGE_SHA": merge,
                "RESULT": "${{ needs.gpu-unit-tests.result }}",
                "GH_TOKEN": "${{ github.token }}",
            },
        )
        for job in (policy_job, report):
            self.assertEqual(
                job["steps"][0]["with"]["ref"], "${{ github.workflow_sha }}"
            )
            self.assertIs(job["steps"][0]["with"]["persist-credentials"], False)

    def test_trigger_contract(self):
        def workflow(name):
            return yaml.load(
                (ROOT / ".github/workflows" / name).read_text(), Loader=yaml.BaseLoader
            )

        relay = workflow("ci-review-relay.yaml")
        triggers = workflow("atom-gpu-unit-test.yaml")["on"]
        self.assertEqual(
            relay["on"]["pull_request_review"]["types"], ["submitted", "dismissed"]
        )
        self.assertEqual(
            triggers["workflow_run"],
            {"workflows": [relay["name"]], "types": ["completed"]},
        )
        self.assertEqual(
            triggers["pull_request_target"],
            {
                "branches": ["main"],
                "types": [
                    "opened",
                    "reopened",
                    "synchronize",
                    "ready_for_review",
                    "converted_to_draft",
                ],
            },
        )
        self.assertEqual(triggers["push"]["branches"], ["main"])
        self.assertEqual(triggers["pull_request"]["branches"], ["main"])
        self.assertIn("workflow_dispatch", triggers)

    def test_initial_status(self):
        step = self.jobs["fork-policy"]["steps"][-1]
        self.assertEqual(step["if"], "steps.check.outputs.head")
        script = 'gh() { printf "%s\\n" "$@"; }\n' + step["run"]
        for decision, state in [
            ("wait", "pending"),
            ("run", "pending"),
            ("skip", "success"),
            ("invalid", None),
        ]:
            result = subprocess.run(
                ["bash", "-euc", script],
                check=False,
                capture_output=True,
                text=True,
                env={
                    "PATH": os.environ["PATH"],
                    "HEAD_SHA": "head",
                    "GITHUB_REPOSITORY": "ROCm/ATOM",
                    "GITHUB_SERVER_URL": "https://github.com",
                    "GITHUB_RUN_ID": "42",
                    "DECISION": decision,
                },
            )
            if state is None:
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
            else:
                self.assertEqual(result.returncode, 0, result.stderr)
                args = result.stdout.splitlines()
                self.assertEqual(args[:2], ["api", "repos/ROCm/ATOM/statuses/head"])
                self.assertIn("context=Fork GPU unit tests", args)
                self.assertIn(f"state={state}", args)
                self.assertIn(
                    "target_url=https://github.com/ROCm/ATOM/actions/runs/42", args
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
        script = action["runs"]["steps"][0]["run"]
        start = script.index('if [ -f "/etc/podinfo/gha-render-devices" ]')
        choose = script[start : script.index('MODEL_HOST_ROOT=""', start)].replace(
            "/etc/podinfo/gha-render-devices", "allocation"
        )
        launch = script[script.index('IMAGE_TAG="') : script.index("docker run -dt")]
        stub = """
docker() { echo "$*"; }
getent() { echo render:x:777:; }
"""
        with tempfile.TemporaryDirectory() as d:
            for devices in (None, "--device /dev/dri/renderD131", ""):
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
                        "ISOLATED": "true",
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
                args = result.stdout.splitlines()[-1]
                for arg in (
                    "run -d --pull always",
                    "--device=/dev/kfd",
                    devices or "--device /dev/dri",
                    "--group-add video",
                    "--group-add 777",
                    "--security-opt=no-new-privileges",
                    "--name test test-image",
                ):
                    self.assertIn(arg, args)
                if devices:
                    self.assertNotIn("--device /dev/dri ", args)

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
                        "EXPECTED": "/trusted-scripts" if merge else ".github/scripts",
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
    "cp .github/scripts test:/trusted-scripts") cp -r .github/scripts trusted-scripts ;;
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
    "exec "*" test bash -lc cd /workspace && bash /trusted-scripts/"*)
      test -f ready
      local command="${!#}"
      grep -qx trusted ".${command##* }" ;;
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

    def test_job_permissions(self):
        read = {"contents": "read", "pull-requests": "read"}
        for writer in ("fork-policy", "report"):
            self.assertEqual(
                self.jobs[writer]["permissions"], {**read, "statuses": "write"}
            )
            self.assertEqual(self.jobs[writer]["runs-on"], "ubuntu-latest")
        self.assertEqual(self.job["permissions"], read)
        self.assertEqual(self.jobs["authorize"]["permissions"], {"contents": "read"})

    def test_serialized_status_writers(self):
        workflow = yaml.safe_load(
            Path(".github/workflows/atom-gpu-unit-test.yaml").read_text()
        )
        relay = yaml.safe_load(
            Path(".github/workflows/ci-review-relay.yaml").read_text()
        )
        self.assertEqual(
            relay["run-name"], "review-relay #${{ github.event.pull_request.number }}"
        )
        self.assertEqual(
            workflow["concurrency"],
            {
                "group": "${{ github.workflow }}-${{\n  github.event_name == 'workflow_run' && format('fork-{0}', github.event.workflow_run.display_title) ||\n  github.event_name == 'pull_request_target' && format('fork-review-relay #{0}', github.event.pull_request.number) ||\n  github.event.pull_request.number || github.ref }}",
                "cancel-in-progress": "${{ github.event_name == 'pull_request' }}",
            },
        )
        report = self.jobs["report"]["steps"]
        self.assertEqual(
            report[-1]["run"], "python3 -I .github/scripts/fork_gpu.py --report"
        )
        self.assertEqual(
            report[-1]["env"]["RESULT"], "${{ needs.gpu-unit-tests.result }}"
        )
        for steps in (self.job["steps"], report):
            verify = next(
                i for i, step in enumerate(steps) if "RECHECK_PR" in step.get("env", {})
            )
            self.assertEqual(
                steps[verify]["env"]["HEAD_SHA"],
                "${{ needs.fork-policy.outputs.head }}",
            )
            self.assertEqual(
                steps[verify]["env"]["RECHECK_PR"],
                "${{ needs.fork-policy.outputs.number }}",
            )
            self.assertEqual(
                steps[verify]["run"], "python3 -I .github/scripts/fork_gpu.py"
            )
            self.assertEqual(steps[verify]["env"]["GH_TOKEN"], "${{ github.token }}")
            self.assertLess(verify, len(steps) - 1)

    def test_credentials_and_host_cleanup_excluded(self):
        steps = {s.get("name"): s for s in self.job["steps"]}
        for name in (
            "Docker Login",
            "Kill all Docker containers and clean up workspace",
        ):
            self.assertEqual(steps[name]["if"], "env.FORK_MERGE == ''")
        self.assertIn("env.FORK_MERGE == ''", steps["Upload JUnit reports"]["if"])

    def test_isolated_launch(self):
        action = yaml.safe_load(
            Path(".github/actions/setup-gpu-container/action.yml").read_text()
        )
        # Existing callers such as MMStar omit this input and need host mounts.
        isolation = action["inputs"]["isolated"]
        self.assertIs(isolation["required"], False)
        self.assertEqual(isolation["default"], "false")
        launch = action["runs"]["steps"][0]
        self.assertEqual(launch["env"]["ISOLATED"], "${{ inputs.isolated }}")
        script = launch["run"]
        self.assertRegex(script, r"exit 0\s+fi\s+docker run -dt")
        isolated = script.split('if [ "$ISOLATED" = "true" ]; then', 1)[1].split(
            "exit 0", 1
        )[0]
        self.assertIn("docker run", isolated)
        for flag in (
            "-v ",
            "--ipc=host",
            "--env-file",
            "--cap-add",
            "--network=host",
            "HF_TOKEN",
        ):
            self.assertNotIn(flag, isolated)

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

    def test_wheel_paths_match(self):
        script = next(
            step["run"] for step in self.job["steps"] if "mktemp" in step.get("run", "")
        )
        for key in ("AITER_WHEEL_OUTPUT_DIR", "AITER_WHL_DIR"):
            self.assertIn(f'{key}=$scratch" >> "$GITHUB_ENV"', script)

    def test_candidate_execution_boundary(self):
        steps = self.job["steps"]
        setup = next(
            i for i, s in enumerate(steps) if "network disconnect" in s.get("run", "")
        )
        verify = next(
            i for i, s in enumerate(steps) if "RECHECK_PR" in s.get("env", {})
        )
        install = next(
            i for i, s in enumerate(steps) if "--no-index" in s.get("run", "")
        )
        for index in (setup, verify, install):
            self.assertEqual(steps[index]["if"], "env.FORK_MERGE != ''")
        self.assertIn(
            'test "$(git rev-parse HEAD)" = "$FORK_MERGE"', steps[install]["run"]
        )
        self.assertLess(setup, verify)
        self.assertLess(verify, install)
        self.assertNotIn("GH_TOKEN", steps[install].get("env", {}))
        self.assertNotIn("statuses", self.job["permissions"])
        action = next(
            step
            for step in steps
            if step.get("uses") == "./.github/actions/setup-gpu-container"
        )
        self.assertEqual(action["with"]["isolated"], "${{ env.FORK_MERGE != '' }}")

    def test_status_ownership_and_retries(self):
        env = {
            "GITHUB_REPOSITORY": "ROCm/ATOM",
            "GITHUB_SERVER_URL": "https://github.com",
            "GITHUB_RUN_ID": "1",
            "HEAD_SHA": "head",
            "MERGE_SHA": "123456789abcdef",
        }
        url = "https://github.com/ROCm/ATOM/actions/runs/"
        for owner, previous, result, expected in [
            ("1", "pending", "success", "success"),
            ("1", "success", "failure", "failure"),
            ("1", "failure", "success", "success"),
            ("1", "pending", "cancelled", "failure"),
            ("2", "failure", "success", None),
            ("2", "pending", "failure", None),
        ]:
            rows = [
                {"context": "Other", "target_url": url + "3"},
                {
                    "context": "Fork GPU unit tests",
                    "target_url": url + owner,
                    "state": previous,
                },
                {
                    "context": "Fork GPU unit tests",
                    "target_url": url + "1",
                    "state": "pending",
                },
            ]
            with (
                self.subTest(owner=owner, previous=previous, result=result),
                patch.dict(os.environ, env, RESULT=result),
                patch.object(policy, "api", return_value=rows) as get,
                patch.object(policy.subprocess, "run") as post,
            ):
                policy.report()
                get.assert_called_once_with("commits/head/statuses?per_page=100", True)
                if expected is None:
                    post.assert_not_called()
                else:
                    post.assert_called_once()
                    args = post.call_args.args[0]
                    self.assertIn("repos/ROCm/ATOM/statuses/head", args)
                    self.assertIn("context=Fork GPU unit tests", args)
                    self.assertIn(f"state={expected}", args)
                    self.assertIn(f"target_url={url}1", args)
                    self.assertIn(
                        f"description=GPU and compile-only tests on merge 123456789abc: {result}",
                        args,
                    )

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
