"""Run from repository root: python -m unittest discover -s .github/scripts -p test_fork_gpu.py"""

import unittest

from fork_gpu import decide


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

    def check(self):
        def get(path, pages=False):
            return {
                "pulls/1": self.pr,
                "pulls/1/files?per_page=100": self.files,
                "pulls/1/reviews?per_page=100": self.reviews,
                "collaborators/reviewer/permission": {
                    "user": {"permissions": self.permissions}
                },
                "commits/refs/pull/1/merge": self.merge,
            }[path]

        return decide(1, get)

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
