# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_DSPARK_CTX_RING_ROWS on a P/D producer (CPU): the rings it sends and the images it keeps hold the same bytes
whether a prefill writes the draft's context K/V of every row or of the rows the rings keep.

Over ``test_join_last_block.py``'s scheduler, block manager, runner and builder, its device one stream that runs late:
a pass has replied, and the next one is scheduled and staged, while its context write is still queued. Here what a write
reads is read when the stream gets there too -- the rows the builder uploaded and the target's taps, both written again
by the next pass -- so a write that found the next pass's would show in the bytes. `Run` checks each image, restored
ring and sent ring against the prompt itself on the way.
"""

# Pytest discovers the imported fixtures by their original names.
# ruff: noqa: F401, F811

import random

import numpy as np
import pytest
import test_join_last_block as joined
from test_draft_window_umbp import umbp_pools
from test_join_last_block import RING, Run, Worker, conversations, moriio, p_env, rm

from atom.spec_decode.draft_window_state import DRAFT_STATE_GROUP

SWITCH = "ATOM_DSPARK_CTX_RING_ROWS"
# New tokens of each turn behind a long prompt: some shorter than a ring, whose window comes in part from the image of
# the turn before, some longer.
TURNS = (100, 1_000, 3_000, 6_000, 20_000, 100, 1_000)


class _LateGroup:
    """An H2D group whose upload reads the host's rows when the stream gets there."""

    def __init__(self, stream):
        self.stream, self.counts, self.uploaded = stream, {}, 0
        # the last context write's mark, and the uploads issued while it was still queued
        self.write, self.behind = 0, 0

    def set_count(self, buffer, count):
        self.counts[id(buffer)] = (buffer, count)

    def publish(self):
        counts, self.counts = list(self.counts.values()), {}
        self.behind += self.stream.done < self.write
        self.uploaded = self.upload(counts)

    def upload(self, counts):
        return self.stream.put(lambda: self.copy(counts))

    @staticmethod
    def copy(counts):
        for buffer, count in counts:
            buffer.gpu[:count].copy_(buffer.cpu[:count])


class _LateWorker(Worker):
    """`Worker` whose context write takes the builder's `ring_rows`, off a tap the stream fills."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        group = self.group = _LateGroup(self.stream)
        self.metadata.model_runner.h2d_groups[DRAFT_STATE_GROUP] = group
        # `ModelRunner._gate_staging_reuse`: the host's rows are free once uploaded
        self.runner._gate_staging_reuse = lambda: self.stream.run_to(group.uploaded)
        self.runner.run_model = self.run_model
        self.tap = np.zeros(len(self.vars["positions"].np), np.int64)
        self.fewer = 0  # passes whose write left rows out

    def run_model(self, input_ids, batch):
        self.calls.append("model")
        values = np.concatenate(
            [
                self.watch.values[r][int(start) : int(start) + int(n)]
                for r, start, n in zip(
                    batch.req_ids, batch.num_cached_tokens, batch.num_scheduled_tokens
                )
            ]
        )

        def run():
            self.tap[:] = -7
            self.tap[: len(values)] = values

        self.stream.put(run)

    def write_context(self, *_):
        self.calls.append("context")
        slots, index = self.vars["draft_ring_slots"].gpu[: self.running], slice(None)
        kept = self.builder.ring_rows(self.running)
        if kept is not None:
            self.fewer += 1
            slots, index = kept.slots, kept.index.numpy()

        def run():
            at, rows = slots.numpy(), self.tap[: self.tap.size][index]
            at, rows = at[at >= 0], rows[: len(at)][at >= 0]
            assert len(np.unique(at)) == len(at) and (rows != -7).all()
            for r, ring in enumerate(self.rows()):
                ring[at] = (rows ^ r)[:, None]

        self.group.write = self.stream.put(run)


@pytest.fixture
def serve(rm, moriio, monkeypatch, umbp_pools):
    monkeypatch.setattr(joined, "Worker", _LateWorker)

    def run(requests, switch, join, **kw):
        monkeypatch.setenv(SWITCH, str(int(switch)))
        return Run(rm, moriio, monkeypatch, umbp_pools, requests, on=join, **kw)

    return run


def _same(every, some):
    """The same passes, and in each image kept and ring sent the same bytes, whole rings of them."""
    assert some.chunks == every.chunks and some.hits == every.hits
    assert some.images.keys() == every.images.keys()
    for h, (end, image) in every.images.items():
        assert some.images[h][0] == end
        np.testing.assert_array_equal(some.images[h][1], image, f"image at {end}")
    assert some.ends.keys() == every.ends.keys()
    for name, ring in every.ends.items():
        np.testing.assert_array_equal(some.ends[name], ring, name)
    assert every.worker.fewer == 0


@pytest.mark.parametrize("join", [False, True])
def test_the_turns_of_a_long_conversation_leave_the_every_row_bytes(serve, join):
    rng, text, turns = random.Random(5), [], []
    for t, grow in enumerate((30_000, *TURNS)):
        text = text + [rng.randrange(1, 9_999) for _ in range(grow)]
        turns.append((f"turn{t}", text, f"turn{t - 1}" if t else None, 0))
    # others whole or in part in the same passes
    requests = turns + conversations(3, n=4)
    every, some = (
        serve(requests, switch, join, blocks=2_000) for switch in (False, True)
    )
    _same(every, some)
    # each turn went on from the image the turn before left near its end, and the short ones computed less than a window
    new = [len(tokens) - some.hits[name] for name, tokens, _, _ in turns[1:]]
    assert all(n <= grow + 2 * 128 for n, grow in zip(new, TURNS)), new
    assert sum(n < RING for n in new) == 5 and some.restores >= len(TURNS)
    # passes left rows out, and the next ones' uploads were issued with such a write still in the queue
    assert some.worker.fewer > 5 and some.worker.group.behind > 1


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("join", [False, True])
def test_random_conversations_leave_the_every_row_bytes(serve, seed, join):
    kw = {"seed": seed, "slots": 2 + 3 * (seed % 2), "blocks": (600, 1_200)[seed // 2]}
    requests = conversations(seed)
    every, some = (serve(requests, switch, join, **kw) for switch in (False, True))
    _same(every, some)
    assert some.restores and some.worker.fewer


@pytest.mark.parametrize("switch", [False, True])
def test_an_upload_ahead_of_a_queued_write_would_show(serve, monkeypatch, switch):
    """What the comparison rests on: with the next pass's rows uploaded at once, not behind the write, a ring is wrong."""

    def at_once(group, counts):
        group.copy(counts)
        return group.uploaded

    monkeypatch.setattr(_LateGroup, "upload", at_once)
    with pytest.raises(AssertionError):
        serve(conversations(2), switch, True, seed=2)
