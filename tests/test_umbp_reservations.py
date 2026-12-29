# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""CPU tests of prefill reservations against a controllable L1 client."""

import array
import os
import threading
import unittest
from collections import deque
from types import SimpleNamespace as NS
from unittest.mock import patch

from atom.kv_transfer.pool.umbp import pool as umbp_pool
from atom.kv_transfer.pool.umbp.connector import UmbpPoolConnectorScheduler
from atom.model_engine.sequence import SequenceType

BEST_EFFORT = "ATOM_UMBP_RESERVE_BEST_EFFORT"


class Client:
    def __init__(self):
        self.grants = deque()
        self.log = []
        self.waiting = threading.Event()
        self.gate = threading.Event()
        self.gate.set()
        self.fail = False
        self.copied = None

    def open(self, pool):
        return 32

    def reserve(self, pool, count, need):
        self.log.append(("reserve", count, need))
        return self.grants.popleft()

    def allocate(self, pool, count, need):
        self.log.append(("allocate", count, need))
        return [0], []

    def wait_writable(self, pool, ticket, slots):
        self.log.append(("wait", ticket, sorted(slots)))
        self.waiting.set()
        if not self.gate.wait(3) or self.fail:
            raise RuntimeError("simulated reservation failure")

    def fetch(self, pool, keys, *, probe_only=False, dst_slots=None):
        if probe_only:
            return (len(keys),)
        self.log.append(("copy", list(dst_slots)))
        copied = dst_slots[: self.copied]
        return copied, [], len(copied), len(copied) * 1024

    def apply(self, pool, kinds, slots, keys, stamp):
        self.log.append(("apply", list(kinds), list(slots)))

    def clear(self, pool):
        self.log.append(("clear",))


def tokens(i):
    return array.array("i", [i])


class TestReserve(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop(BEST_EFFORT, None)
        self.client = Client()
        self.pool = umbp_pool.UmbpL1Pool(
            self.client, (1, 2, 3), "P", 32, transport="fabric"
        )
        self.pool.enable_reservations(128)
        self.connector = UmbpPoolConnectorScheduler.__new__(UmbpPoolConnectorScheduler)
        self.connector.pool = NS(umbp=self.pool)

    def tearDown(self):
        self.client.gate.set()
        if self.pool._executor:
            self.pool._executor.shutdown(wait=True)

    def take(self, ids, dirty, ticket=1, evicted=()):
        self.client.grants.append((ids, evicted, ticket, dirty))
        self.pool.prepare(len(ids))
        for slot in ids:
            self.assertEqual(self.pool.pop(), slot)
            self.pool.allocate(slot)

    def run_batch(self, ids, cursor, width, kind=SequenceType.PREFILL):
        seq = NS(id=42, block_table=ids, type=kind, num_cached_tokens=cursor)
        self.connector.note_scheduled_tokens({42: seq}, [width])

    @property
    def waits(self):
        return [row for row in self.client.log if row[0] == "wait"]

    def enable_best_effort(self):
        calls = []
        original = self.client.wait_writable

        def wait(pool, ticket, slots, *, drop_queued=None):
            calls.append((ticket, sorted(slots), drop_queued))
            original(pool, ticket, slots)

        self.client.wait_writable = wait
        with (
            patch.dict(os.environ, {BEST_EFFORT: "1"}),
            self.assertLogs("atom", level="INFO") as logs,
        ):
            self.pool.enable_reservations(128)
        self.assertIn("best_effort=1", logs.output[-1])
        # The flag has left the environment before either demand path runs.
        return calls

    def test_best_effort_only_for_compute_demand(self):
        calls = self.enable_best_effort()
        self.take([1, 2, 3, 4], [1, 2, 3, 4], ticket=5)
        self.assertEqual(calls, [])
        self.run_batch([1, 2, 3, 4], 0, 129)
        self.assertEqual(calls, [(5, [1, 2], True)])
        self.run_batch([1, 2, 3, 4], 0, 129)
        self.pool.free(3)
        self.pool.flush()
        self.pool.clear_index()
        self.assertEqual(calls, [(5, [1, 2], True), (5, [3], None), (5, [4], None)])

    def test_best_effort_fetch_still_waits_for_active_reads(self):
        calls = self.enable_best_effort()
        c, p = self.client, self.pool
        c.gate.clear()
        c.grants.append(([1, 2], [], 3, [2]))
        self.assertTrue(p.fetch_async(11, [101, 102], tokens))
        self.assertTrue(c.waiting.wait(1))
        self.assertEqual(calls, [(3, [2], True)])
        self.assertFalse(any(r[0] == "copy" for r in c.log))
        c.gate.set()
        self.assertTrue(p.wait_fetch(11, 1))
        self.assertEqual(p._reservation_for, {2: 3})
        self.assertEqual(p._fetch_destinations, {1, 2})
        self.assertEqual(c.log[-1], ("copy", [1, 2]))
        p.poll_fetches()
        self.assertEqual(p.lookup(102), 2)
        self.assertFalse(p._reservation_for)

    def test_best_effort_worker_error_quarantines_slots(self):
        calls = self.enable_best_effort()
        self.client.fail = True
        self.client.grants.append(([1], [], 4, [1]))
        self.pool.fetch_async(11, [101], tokens)
        self.assertTrue(self.pool.wait_fetch(11, 1))
        with self.assertRaises(umbp_pool.FabricFetchInDoubtError):
            self.pool.poll_fetches()
        self.assertEqual(calls, [(4, [1], True)])
        self.assertFalse(any(e[0] == "copy" for e in self.client.log))
        self.assertEqual(self.pool._fetch_destinations, {1})
        self.assertEqual(self.pool._reservation_for, {1: 4})

    def test_best_effort_unsupported_kwarg_fails_closed(self):
        with patch.dict(os.environ, {BEST_EFFORT: "1"}):
            self.pool.enable_reservations(128)
        self.take([1], [1])
        with self.assertRaises(umbp_pool.FabricFetchInDoubtError) as caught:
            self.run_batch([1], 0, 1)
        self.assertIsInstance(caught.exception.__cause__, TypeError)
        self.assertEqual(self.pool._reservation_for, {1: 1})

    def test_default_uses_legacy_client_even_if_env_changes(self):
        os.environ[BEST_EFFORT] = "1"
        self.take([1], [1])
        self.run_batch([1], 0, 1)
        self.client.grants.append(([2], [], 2, [2]))
        self.pool.fetch_async(11, [102], tokens)
        self.assertTrue(self.pool.wait_fetch(11, 1))
        self.pool.poll_fetches()
        self.assertEqual(self.waits, [("wait", 1, [1]), ("wait", 2, [2])])

    def test_full_context_subset_multi_ticket(self):
        self.take([0, 1, 2], [0, 2], ticket=91)
        self.take([3, 4], [3, 4], ticket=92)
        ids = list(range(5))
        self.assertFalse(self.waits)
        self.run_batch(ids, 128, 128)
        self.assertEqual(self.waits, [("wait", 91, [0])])  # read prefix too
        self.run_batch(ids, 256, 129)
        self.assertEqual(self.waits[1:], [("wait", 91, [2]), ("wait", 92, [3])])
        self.run_batch(ids, 256, 129)
        self.assertEqual(len(self.waits), 3)
        self.run_batch(ids, 0, 1, SequenceType.DECODE)
        self.assertEqual(self.waits[-1], ("wait", 92, [4]))
        self.assertEqual(self.pool._reservation_for, {})

    def test_fresh_stash_and_eviction(self):
        self.client.grants.append(([4, 5], [], 0, []))
        self.pool.prepare(1)
        self.assertEqual(self.pool.pop(), 4)
        self.pool.allocate(4)
        self.pool.publish(4, 78, tokens(78))
        self.pool.free(4)
        self.assertEqual(self.pool.pop(), 5)
        self.pool.allocate(5)
        self.assertEqual(self.pool.lookup(78), 4)
        self.take([4], [4], 13, [umbp_pool._key(78)])
        self.assertEqual(self.pool.lookup(78), -1)
        self.assertEqual(self.pool.blocks_evicted, 1)
        self.assertFalse(self.waits)
        self.run_batch([4], 0, 1)
        self.assertEqual(self.waits, [("wait", 13, [4])])

    def test_untouched_tail_waits_before_release_and_regrant(self):
        self.take([1, 2, 3], [1, 2, 3])
        self.run_batch([1, 2, 3], 0, 1)
        for i in (1, 2, 3):
            self.pool.free(i)
        self.take([2], [2], ticket=2)
        self.assertEqual(
            self.client.log[2:4], [("wait", 1, [2, 3]), ("apply", [2, 2, 2], [1, 2, 3])]
        )
        self.run_batch([2], 0, 1)
        self.assertEqual(self.waits[-1], ("wait", 2, [2]))

    def test_worker_ownership_and_short_copy(self):
        c, p = self.client, self.pool
        c.gate.clear()
        c.copied = 1
        c.grants.append(([1, 2, 3], [], 12, [1, 3]))
        self.assertTrue(p.fetch_async(42, [111, 222, 333], tokens))
        self.assertTrue(c.waiting.wait(1))
        self.assertEqual(self.waits, [("wait", 12, [1, 3])])
        self.assertFalse(any(e[0] == "copy" for e in c.log))
        self.assertEqual(p.num_used, 3)
        self.assertTrue(p.fetch_pending(42))
        with self.assertRaises(RuntimeError):
            p.free(1)
        with self.assertRaises(RuntimeError):
            self.run_batch([2], 0, 1)
        # The owner's request disappears. Other allocations keep running.
        self.take([7], [])
        self.run_batch([7], 0, 1)
        c.gate.set()
        self.assertTrue(p.wait_fetch(42, 1))
        self.assertEqual(p._reservation_for, {1: 12, 3: 12})
        self.assertEqual(p.num_used, 4)
        self.assertEqual(p.lookup(111), -1)
        p.poll_fetches()
        self.assertEqual(p.num_used, 1)
        self.assertEqual(p.lookup(111), 1)
        self.assertEqual(p.lookup(222), -1)
        self.assertFalse(p._reservation_for)
        self.assertFalse(p._fetch_destinations)
        p.flush()
        self.assertEqual(len(self.waits), 1)
        self.assertEqual(c.log[-2], ("copy", [1, 2, 3]))

    def test_raw_units_are_fenced_before_they_are_handed_out(self):
        # A draft window checkpoint image writes its units as soon as it has
        # them, outside any prefill chunk: what UMBP still saves there first.
        pool = umbp_pool.UmbpL1Pool(
            self.client, (1, 2, 3), "P", 32, transport="fabric", raw_units=True
        )
        pool.enable_reservations(128)
        self.client.grants.append(([6, 7], [], 9, [7]))
        self.assertEqual(pool.reserve_units(2, "image"), [6, 7])
        self.assertEqual(self.waits, [("wait", 9, [7])])
        self.assertNotIn(7, pool._reservation_for)

    def test_fetch_threads_follow_the_flag(self):
        for value, threads in (("4", 4), ("8", 8), ("0", 1)):
            self.pool._executor = None
            with patch.dict(os.environ, {"ATOM_POOL_FETCH_THREADS": value}):
                self.assertEqual(self.pool._fetch_executor()._max_workers, threads)
            self.pool._executor.shutdown()
        self.pool._executor = None

    def test_failed_submit_keeps_reserved_destinations_held(self):
        self.client.grants.append(([1], [], 77, [1]))
        with (
            patch.object(
                self.pool._fetch_executor(),
                "submit",
                side_effect=RuntimeError("thread start failed"),
            ),
            self.assertRaises(umbp_pool.FabricFetchInDoubtError),
        ):
            self.pool.fetch_async(11, [101], tokens)
        self.assertEqual(self.pool._fetch_destinations, {1})
        self.assertEqual(self.pool._reservation_for, {1: 77})
        for action in (self.pool.clear_index, self.pool.close):
            with self.assertRaises(umbp_pool.FabricFetchInDoubtError):
                action()
        self.assertFalse(any(e[0] in ("apply", "clear") for e in self.client.log))

    def test_failed_worker_wait_does_not_copy_or_release(self):
        c, p = self.client, self.pool
        c.fail = True
        c.grants.append(([1, 2], [], 80, [1]))
        p.fetch_async(42, [11, 22], tokens)
        self.assertTrue(p.wait_fetch(42, 1))
        with self.assertRaises(umbp_pool.FabricFetchInDoubtError):
            p.poll_fetches()
        self.assertEqual(p.num_used, 2)
        self.assertIn(42, p._fetches)
        self.assertFalse(any(e[0] in ("copy", "apply") for e in c.log))
        for call in (
            p.flush,
            p.clear_index,
            p.close,
            lambda: self.run_batch([1], 0, 1),
        ):
            with self.assertRaises(umbp_pool.FabricFetchInDoubtError):
                call()

    def test_failed_compute_wait_is_sticky(self):
        self.take([1], [1])
        self.client.fail = True
        with self.assertRaises(umbp_pool.FabricFetchInDoubtError):
            self.run_batch([1], 0, 1)
        self.client.fail = False
        with self.assertRaises(umbp_pool.FabricFetchInDoubtError):
            self.pool.flush()
        self.assertEqual(self.pool._reservation_for, {1: 1})

    def test_failed_release_wait_blocks_apply(self):
        self.take([1], [1])
        self.pool.free(1)
        self.client.fail = True
        with self.assertRaises(umbp_pool.FabricFetchInDoubtError):
            self.pool.flush()
        self.assertFalse(any(e[0] == "apply" for e in self.client.log))
        self.assertEqual(self.pool._op_slots, [1])

    def test_bad_ticket(self):
        with self.assertRaises(umbp_pool.FabricFetchInDoubtError):
            self.take([1], [1], ticket=0)
        self.assertFalse(self.pool._stash)

    def test_duplicate_grant_while_fetch_active(self):
        self.client.gate.clear()
        self.client.grants.append(([5], [], 80, [5]))
        self.pool.fetch_async(42, [111], tokens)
        self.assertTrue(self.client.waiting.wait(1))
        with self.assertRaises(umbp_pool.FabricFetchInDoubtError):
            self.take([5], [5], ticket=81)
        self.assertEqual(self.pool._reservation_for, {5: 80})
        self.assertFalse(self.pool._stash)

    def test_mixed_rows_and_same_ticket(self):
        self.take([0, 1, 2, 3, 4], [0, 1, 2, 3, 4], ticket=99)
        seqs = {
            10: NS(
                id=10,
                type=SequenceType.PREFILL,
                num_cached_tokens=128,
                block_table=[0, 1, 2],
            ),
            11: NS(
                id=11,
                type=SequenceType.DECODE,
                num_cached_tokens=128,
                block_table=[0, 3, 4],
            ),
        }
        self.connector.note_scheduled_tokens(seqs, [128, 1])
        self.assertEqual(self.waits, [("wait", 99, [0, 1, 3, 4])])
        self.assertEqual(self.pool._reservation_for, {2: 99})

    def test_missing_rpc_fails_at_startup(self):
        self.client.wait_writable = None
        with self.assertRaisesRegex(RuntimeError, "reservation support"):
            self.pool.enable_reservations(128)

    def test_wrong_prefill_span_cannot_dispatch(self):
        self.take([0], [0], ticket=80)
        with self.assertRaisesRegex(RuntimeError, "short prefill"):
            self.run_batch([0], 128, 1)
        with self.assertRaisesRegex(RuntimeError, "publishing unfenced"):
            self.pool.publish(0, 111, tokens(0))
        self.assertFalse(self.waits)

    def test_drain_before_clear(self):
        self.take([1], [1], ticket=55)
        self.client.grants.append(([3], [], 56, [3]))
        self.pool.fetch_async(9, [123], tokens)
        self.pool.clear_index()
        self.assertFalse(self.pool._reservation_for)
        self.assertEqual(self.pool.lookup(123), -1)
        self.assertEqual(self.client.log[-1], ("clear",))
        self.assertEqual(self.client.log[-2], ("apply", [2], [3]))
        self.assertEqual(self.waits, [("wait", 56, [3]), ("wait", 55, [1])])

    def test_opt_in_by_role(self):
        for role, env, enabled in [
            ("kv_producer", "1", True),
            ("kv_producer", "0", False),
            ("kv_consumer", "1", False),
        ]:
            p = umbp_pool.UmbpL1Pool(
                self.client, (1, 2, 3), "pool", 32, transport="fabric"
            )
            cfg = NS(
                kv_transfer_config={
                    "kv_connector": "multi",
                    "connectors": [
                        {"kv_connector": "moriio", "kv_role": role},
                        {"kv_connector": "umbp_pool"},
                    ],
                },
                pipeline_parallel_size=4,
                kv_cache_block_size=128,
            )
            self.connector.config = NS(kv_transfer_config={"kv_connector": "umbp_pool"})
            self.connector.settings = NS(transport="fabric", share_ratio=1.0)
            with (
                patch.dict(os.environ, {"ATOM_UMBP_RESERVE": env}),
                patch.object(
                    umbp_pool, "make_umbp_block_pool", return_value=NS(umbp=p)
                ),
            ):
                self.connector.make_block_pool(cfg, 32)
            self.assertEqual(p.reservations_enabled, enabled)
            if not enabled:
                p.prepare(1)
                self.assertEqual(self.client.log[-1][0], "allocate")


if __name__ == "__main__":
    unittest.main(verbosity=2)
