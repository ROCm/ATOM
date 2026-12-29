# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_OUTPUTS_BY_WORDS over a run of steps, on the CPU: the runner's ids, counts and
drafts are the last step's, although every step writes them into the same buffers and
the launches that tell them run late. The card is a list of launches that go on by one
whenever the host looks; a launch reads its sources when it runs."""

import sys
import types
from collections import deque

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.utils import host_words

K, MAX_BS = 3, 2


@pytest.fixture(scope="module")
def runner_module():
    with atom_without_aiter() as load:
        yield load("atom.model_engine.model_runner")


class Card:
    """One stream."""

    def __init__(self):
        self.queue, self.ran = deque(), 0

    def go_on(self, _seconds=0):
        assert self.queue, "the host waits for a launch that was never made"
        self.queue.popleft()()
        self.ran += 1

    def tell_words(self, first, second, words, n0, n, tag):
        def launch():
            values = [first.reshape(-1)] + [second.reshape(-1)] * (n > n0)
            words[:n] = (torch.cat(values) + 1) | tag << 18

        self.queue.append(launch)


class Copied:
    """What a prefill's step hands over by a copy, there already."""

    def __init__(self, *values):
        self.values = [torch.as_tensor(v, dtype=torch.int32).clone() for v in values]

    def synchronize(self):
        pass


@pytest.fixture
def card(monkeypatch):
    card = Card()
    kernel = types.ModuleType("atom.utils.tell_kernel")
    kernel.tell_words = card.tell_words
    monkeypatch.setitem(sys.modules, "atom.utils.tell_kernel", kernel)
    monkeypatch.setattr(host_words.time, "sleep", card.go_on)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: None)
    return card


def _processor(mod):
    p = object.__new__(mod.tokenIDProcessor)
    p.is_deferred_out, p.num_spec_tokens, p.async_copy_stream = True, K, None
    p._output_request_capacity = MAX_BS
    words = lambda count, dtype: torch.zeros(count, dtype=torch.int32)
    p.teller = host_words.Teller(MAX_BS * (K + 3), words)

    def copy(source, handle, ready, gpu_logprobs=None):
        done = Copied(source)
        handle.append((done.values[0], done, None))
        p.logprobs_cpu.append(None)

    p.send_to_cpu_async = copy
    p.clean()
    return p


def _verdict(step, reqs):
    """Step ``step``'s verify for ``reqs``: ids [n, K + 1], counts [2, n], drafts."""
    bonus = [(step + r) % (K + 1) for r in reqs]
    ids = [
        [1000 * step + 10 * r + j if j <= b else -1 for j in range(K + 1)]
        for r, b in zip(reqs, bonus)
    ]
    drafts = [[100_000 + 1000 * step + 10 * r + j for j in range(K)] for r in reqs]
    return ids, [bonus, [K - b for b in bonus]], drafts


STEPS = [
    # requests of a verify, or of a prefill that samples, or a chunk that does not
    ("prefill", [0]),
    ("verify", [0]),
    ("verify", [0]),
    ("chunk", [1]),
    ("verify", [0]),
    ("prefill", [1]),
    ("verify", [0, 1]),
    ("verify", [0, 1]),
    ("flush", [2]),
    ("verify", [1, 0]),
    ("verify", [1]),
    ("prefill", [3]),
    ("verify", [1, 3]),
    ("verify", [3]),
    ("verify", [3]),
]


def test_every_step_hands_out_the_last_ones_outputs(runner_module, card):
    p = _processor(runner_module)
    out = torch.zeros(MAX_BS, K + 1, dtype=torch.int32)
    status = torch.zeros(3, MAX_BS, dtype=torch.int32)
    drafts = torch.zeros(MAX_BS, K + 1, dtype=torch.int32)  # a buffer of rows wider

    last = None  # (requests, ids, counts, drafts) of the step before, not flushed
    counts = None
    for step, (kind, reqs) in enumerate(STEPS, 1):
        n = len(reqs)
        batch = types.SimpleNamespace(req_ids=list(reqs), total_seqs_num=n)
        if kind == "chunk":
            continue
        if kind == "flush":
            taken = p.take_prev_output()
            assert taken[0] == {r: _emitted(i) for r, i in zip(last[0], last[1])}
            assert taken[2].tolist() == counts[1] and taken[3].tolist() == counts[0]
            assert taken[4].tolist() == last[3]
            last = (last[0], None, None, None)
            continue
        # the next step's preparation takes the status first
        rejected, bonus = p.recv_spec_status()
        if counts is None:
            assert rejected is None
        else:
            assert (bonus.tolist(), rejected.tolist()) == tuple(counts)
        ids, counts, drafted = _verdict(step, reqs)
        if kind == "prefill":
            ids, counts = [[i[0]] for i in ids], [[0] * n, [0] * n]
            told = None
            sampled = torch.tensor(ids, dtype=torch.int32).view(-1)
            p.spec_status_queue.expect(Copied(counts))
        else:
            card.queue.append(
                lambda ids=ids, counts=counts, n=n: (
                    out[:n].copy_(torch.tensor(ids)),
                    status[:2, :n].copy_(torch.tensor(counts)),
                )
            )
            sampled = out[:n]
            told = p.tell_verdict(status[:2, :n], sampled)
            p.spec_status_queue.expect(told)
        handed, _ = p.prepare_sampled_ids(batch, sampled, None, told=told)
        card.queue.append(
            lambda drafted=drafted, n=n: drafts[:n, 1:].copy_(torch.tensor(drafted))
        )
        given = p.prepare_draft_ids(batch, drafts[:n, 1:])
        if last is not None and last[1] is not None:
            assert handed == {r: _emitted(i) for r, i in zip(last[0], last[1])}, step
            assert given.tolist() == last[3], step
        last = (reqs, ids, counts, drafted)
    p.clean()  # waits for what is still on its way
    assert not card.queue and len(p.teller.rooms) >= 4
    assert p.recv_spec_status() == (None, None)


def _emitted(row):
    return tuple(i for i in row if i != -1)


def test_only_ids_of_32_bits_are_told(runner_module, card):
    p = _processor(runner_module)
    counts, wide = torch.zeros(2, 1, dtype=torch.int32), torch.zeros(1, 4).long()
    assert p.tell_verdict(counts, wide) is None and not card.queue


def test_a_told_output_is_the_callers_own(runner_module, card):
    """The queue's arrays are copies: a later step's words change none of them."""
    p = _processor(runner_module)
    ids = torch.arange(8, dtype=torch.int32).view(2, 4)
    p.send_draft_token_ids_to_cpu(ids[:, 1:])
    first = p.recv_draft_token_ids()
    ids += 50
    p.send_draft_token_ids_to_cpu(ids[:, 1:])
    second = p.recv_draft_token_ids()
    assert first.tolist() == [[1, 2, 3], [5, 6, 7]]
    assert np.array_equal(second, first + 50)
