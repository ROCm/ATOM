"""Run from repository root: python -m unittest discover -s .github/scripts -p test_fork_gpu.py"""

import unittest
from pathlib import Path
from urllib.error import HTTPError

import yaml
from fork_gpu import decide, still_approved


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

    def check(self, recheck=False):
        def get(path, pages=False):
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

        if recheck:
            return still_approved(1, "h", get)
        return decide(1, get)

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
        self.assertIn(
            "github.event.pull_request.head.repo.id == github.event.repository.id",
            self.job["if"],
        )
        self.assertIn("needs.fork-policy.outputs.merge != ''", self.job["if"])
        self.assertNotIn("== 'pull_request'", self.jobs["fork-policy"]["if"])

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
        script = action["runs"]["steps"][0]["run"]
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
        self.assertLess(setup, verify)
        self.assertLess(verify, install)
        self.assertNotIn("GH_TOKEN", steps[install].get("env", {}))
        self.assertNotIn("statuses", self.job["permissions"])
        action = next(
            step
            for step in steps
            if step.get("uses") == "./.github/actions/setup-gpu-container"
        )
        self.assertIn("FORK_MERGE", action["with"]["isolated"])
