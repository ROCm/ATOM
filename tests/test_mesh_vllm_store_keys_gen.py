# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Which captured prompts atom/mesh/tests/fixtures/kv_storage/gen_vllm_store_keys_dsv41.py
writes as cases, without an engine or a Store: the events are built here with the script's
own chain, and a stand-in tells which keys the Store holds.
"""

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import msgspec

FIXTURES = Path(__file__).resolve().parents[1] / "atom/mesh/tests/fixtures/kv_storage"
SPEC = importlib.util.spec_from_file_location(
    "gen_vllm_store_keys_dsv41", FIXTURES / "gen_vllm_store_keys_dsv41.py"
)
GEN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GEN)

SIZE = 4
A, B, C = [1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]


def stored(tokens, hashes=None):
    """The event of a store that starts a chain, as an engine publishes it."""
    if hashes is None:
        hashes = [int.from_bytes(h[-8:], "big") for h in GEN.chain(tokens, SIZE)]
    return {
        "type": "BlockStored",
        "parent_block_hash": None,
        "kv_cache_spec_kind": "mla_attention",
        "medium": "GPU",
        "block_size": SIZE,
        "token_ids": tokens,
        "block_hashes": hashes,
    }


def keys_of(tokens):
    return [f"{GEN.PREFIX}@{h.hex()}" for h in GEN.chain(tokens, SIZE)]


def store_without(*absent):
    """A Store that holds every key but `absent`."""
    return lambda keys: {key: key not in absent for key in keys}


def select(batches, held):
    with contextlib.redirect_stdout(io.StringIO()):
        return GEN.select(batches, held)


class SelectTest(unittest.TestCase):
    def test_a_store_the_master_lacks_a_key_of_does_not_hide_a_later_one(self):
        # A+B is left out because the Store lacks B's key; A+C, which starts with the same
        # block, is whole in the Store and is the case.
        held = store_without(keys_of(A + B)[1])
        cases = select([[stored(A + B)], [stored(A + C)]], held)
        self.assertEqual([case["tokens"] for case in cases], [A + C])
        self.assertEqual(cases[0]["name"], "dsv41-engine/0")
        self.assertEqual(cases[0]["keys"], keys_of(A + C))

    def test_a_store_with_other_event_hashes_does_not_hide_a_later_one(self):
        cases = select([[stored(A + B, hashes=[1, 2]), stored(A + C)]], store_without())
        self.assertEqual([case["tokens"] for case in cases], [A + C])

    def test_a_first_block_is_a_case_once(self):
        cases = select([[stored(A + B), stored(A + C), stored(B + C)]], store_without())
        self.assertEqual([case["tokens"] for case in cases], [A + B, B + C])
        self.assertEqual(
            [case["name"] for case in cases], ["dsv41-engine/0", "dsv41-engine/1"]
        )


class KeysTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def capture(self, *batches):
        path = self.root / "capture.jsonl"
        with open(path, "w") as f:
            for seq, events in enumerate(batches):
                payload = msgspec.msgpack.encode([0.0, events])
                f.write(json.dumps({"seq": seq, "payload": payload.hex()}) + "\n")
        return str(path)

    def run_keys(self, out, capture, held):
        asked = lambda _admin, keys: held(keys)
        with (
            mock.patch.object(GEN, "held", asked),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            GEN.keys("http://store.invalid", str(out), [capture])

    def test_no_case_is_an_error_and_writes_nothing(self):
        out = self.root / "out.jsonl"
        for batches, held in (
            ([], store_without()),  # an empty capture
            ([[stored(A + B)]], store_without(keys_of(A + B)[1])),
        ):
            with self.assertRaises(SystemExit) as raised:
                self.run_keys(out, self.capture(*batches), held)
            self.assertNotIn(raised.exception.code, (None, 0))
            self.assertFalse(out.exists())

    def test_no_case_leaves_an_earlier_fixture_as_it_was(self):
        out = self.root / "out.jsonl"
        out.write_text("an earlier fixture\n")
        with self.assertRaises(SystemExit):
            self.run_keys(out, self.capture(), store_without())
        self.assertEqual(out.read_text(), "an earlier fixture\n")

    def test_cases_are_written_one_a_line(self):
        out = self.root / "out.jsonl"
        self.run_keys(out, self.capture([stored(A + B)], [stored(C)]), store_without())
        lines = out.read_text().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertEqual(
            json.loads(lines[0]),
            {
                "name": "dsv41-engine/0",
                "hash": "sha256",
                "seed": GEN.SEED,
                "hash_block_tokens": SIZE,
                "block_tokens": SIZE,
                "lookahead_tokens": 0,
                "key_prefix": GEN.PREFIX,
                "tokens": A + B,
                "keys": keys_of(A + B),
                "event_hashes": [
                    str(int.from_bytes(h[-8:], "big")) for h in GEN.chain(A + B, SIZE)
                ],
            },
        )
        self.assertEqual(
            lines[0], json.dumps(json.loads(lines[0]), separators=(",", ":"))
        )

    def test_the_committed_fixture_is_what_the_script_writes(self):
        # Every committed case passes the script's own selection again (the Store stand-in
        # holds the case's keys and no others), and comes out byte for byte.
        fixture = FIXTURES / "vllm_store_keys_dsv41.jsonl"
        cases = [json.loads(line) for line in fixture.read_text().splitlines()]
        self.assertTrue(cases)
        written = {key for case in cases for key in case["keys"]}
        events = [
            stored_event(case["tokens"], case["event_hashes"], case["block_tokens"])
            for case in cases
        ]
        out = self.root / "out.jsonl"
        self.run_keys(
            out,
            self.capture(events),
            lambda keys: {key: key in written for key in keys},
        )
        self.assertEqual(out.read_bytes(), fixture.read_bytes())


def stored_event(tokens, event_hashes, size):
    event = stored(tokens, hashes=[int(h) for h in event_hashes])
    event["block_size"] = size
    return event


if __name__ == "__main__":
    unittest.main()
