# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`doctor analyze` on decision records the router wrote.

tests/fixtures/mesh_doctor holds the first 40 requests of three runs of the
mocker's `agentic` scenario (2 workers of 2 DP ranks, /generate requests of
token ids) under `agentic`, `round_robin` and `dp_sticky`, recorded with
`--decision-record-dir` and `--decision-record-tokenize`: the record file,
the client's rows and the run block, no scrapes. The workers' own count of
the reused tokens is in the client's rows, so the replay of the recorded
placements can be set against it.
"""

import sys
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / ".github/scripts/atomesh/observability"
sys.path[:0] = [str(SCRIPTS)]

from doctor import records, scorecard

RUNS = Path(__file__).resolve().parent / "fixtures/mesh_doctor"


class RealRecordsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cards = {
            policy: scorecard.analyze(RUNS / f"run_agentic_{policy}")
            for policy in ("agentic", "round_robin", "dp_sticky")
        }

    def test_the_files_are_read_whole(self):
        for policy in self.cards:
            read = records.read(RUNS / f"run_agentic_{policy}")
            self.assertEqual((len(read.legs), len(read.ends)), (40, 40), policy)
            self.assertEqual(
                (read.dropped, read.cut_off, read.sample), (0, [], 1.0), policy
            )
            self.assertEqual(len(read.chains.rows), 40, policy)
            self.assertEqual(read.chains.block, 16, policy)
            self.assertEqual(read.chains.foreign, set(), policy)

    def test_the_replay_of_the_recorded_placements_is_what_the_workers_counted(self):
        for policy, card in self.cards.items():
            self.assertTrue(card["validity"]["ok"], card["validity"]["reasons"])
            joined = card["window"]["joined"]
            self.assertEqual((joined["value"], joined["n"]), (1.0, 40), policy)
            self.assertIn("router/decisions-*.ndjson, by request id", joined["source"])
            cache = card["cache"]
            self.assertIn("the decision records' chains", cache["L3"]["source"])
            self.assertTrue(cache["L3"]["source"].endswith("(decision records)"))
            # The client's rows carry each worker's own count.
            self.assertLess(
                abs(cache["L3"]["value"] - cache["L5_client"]["value"]), 0.01, policy
            )
            self.assertGreaterEqual(cache["L0"]["value"], cache["L3"]["value"], policy)
        exact = self.cards["agentic"]["cache"]
        self.assertAlmostEqual(
            exact["L3"]["value"], exact["L5_client"]["value"], places=6
        )
        # Dealing requests in turn reuses far less than either policy that keeps a session's unit.
        reuse = {p: c["cache"]["L3"]["value"] for p, c in self.cards.items()}
        self.assertLess(reuse["round_robin"], reuse["dp_sticky"] - 0.2)
        self.assertLess(reuse["round_robin"], reuse["agentic"] - 0.2)

    def test_what_the_rows_of_each_policy_give(self):
        agentic = self.cards["agentic"]
        self.assertEqual(agentic["info"]["comparable_coverage"]["value"], 1.0)
        self.assertEqual(
            sum(b["n"] for b in agentic["decision"]["branches"].values()), 40
        )
        self.assertIn(
            "branch of the decision rows",
            next(iter(agentic["decision"]["branches"].values()))["source"],
        )
        self.assertIn("miss_by_reason", agentic["info"])
        self.assertIn("ttft_by_branch", agentic["decision"])
        for policy in ("round_robin", "dp_sticky"):
            reasons = self.cards[policy]["validity"]["reasons"]
            self.assertIn(
                f"info.miss_by_reason: the candidates of {policy}'s decision rows have no reusable "
                "tokens by tier (the policy weighs none): the miss cannot be split by where the blocks were",
                reasons,
            )
            self.assertIn(
                "info, decision: 40 decision rows carry no prompt token count: the client's count "
                "of the request stands in, in the numbers taken from the rows",
                reasons,
            )
            self.assertEqual(
                self.cards[policy]["info"]["comparable_coverage"]["value"], 0.0
            )

    def test_the_wait_before_dispatch_comes_from_the_end_rows(self):
        for policy, card in self.cards.items():
            wait = card["overhead"]["dispatch_wait_ms"]
            self.assertEqual(
                wait["source"], "mean t_dispatch_ms of the decision records' end rows"
            )
            self.assertEqual(wait["n"], 40, policy)
            self.assertTrue(0.5 < wait["value"] < 50.0, wait)


if __name__ == "__main__":
    unittest.main()
