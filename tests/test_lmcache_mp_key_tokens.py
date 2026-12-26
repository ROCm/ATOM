# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A transfer's key tokens from the worker copy's cached tuple (`key_tokens`,
`HeldTokens.prefix`) are the ones the whole-prefix list gave (`token_list`):
equal LMCache keys and byte-identical encoded keys, for growing prefixes,
re-asked shorter prefixes, reused request ids and threads asking together."""

import random
import threading
from array import array
from dataclasses import dataclass, field
from types import SimpleNamespace

import msgspec
import pytest

from atom.kv_transfer.offload.mp import token_shipping
from atom.kv_transfer.offload.mp.token_shipping import (
    HeldTokens,
    ShippedTokens,
    TokenShipper,
    WorkerTokens,
    key_tokens,
    token_list,
)


@pytest.fixture(autouse=True)
def _reuse_on(monkeypatch):
    monkeypatch.setattr(token_shipping, "KEY_TUPLE_REUSE", True)


def test_off_by_default_a_key_is_the_list_and_no_tuple_is_kept(monkeypatch):
    """Unset, `key_tokens` builds the whole-prefix list as before, and the
    copy keeps no tuple, so a finished request seeds nothing."""
    monkeypatch.setattr(token_shipping, "KEY_TUPLE_REUSE", False)
    worker = WorkerTokens()
    req = SimpleNamespace(
        req_id=1, token_ids=ShippedTokens(0, 4, array("i", [300, 301, 302, 303]))
    )
    worker.resolve(SimpleNamespace(requests=[req], token_drops=()))
    key = key_tokens(req.token_ids)
    assert isinstance(key, list) and key == [300, 301, 302, 303]
    worker.resolve(SimpleNamespace(requests=[], token_drops=(1,)))
    assert worker._recent == []


def test_off_a_key_skips_the_tuple_probe_and_a_copy_takes_no_lock(monkeypatch):
    """Unset, the switch costs nothing per transfer or per new copy: no
    `as_tuple` probe in `key_tokens`, no lock in a new `HeldTokens`."""
    monkeypatch.setattr(token_shipping, "KEY_TUPLE_REUSE", False)

    class Probed(list):
        @property
        def as_tuple(self):
            raise AssertionError("probed with the switch off")

    assert key_tokens(Probed([1, 2])) == [1, 2]
    assert HeldTokens()._lock is None


def _ship(shipper, workers, seq, ends):
    """Ship `seq` to each worker at every end; yield the resolved requests."""
    for end in ends:
        shipped = shipper.ship(seq, end)
        out = []
        for w in workers:
            req = SimpleNamespace(req_id=seq.id, token_ids=shipped)
            w.resolve(SimpleNamespace(requests=[req], token_drops=()))
            out.append(req)
        yield end, out


def _seq(n, seed=0, sid=1):
    rng = random.Random(seed)
    return SimpleNamespace(id=sid, token_ids=[rng.randrange(163840) for _ in range(n)])


def test_key_tokens_equal_the_whole_prefix_list_as_the_prefix_grows():
    seq = _seq(70_000)
    shipper, worker = TokenShipper(), WorkerTokens()
    ends = [1024, 1024, 4096, 9000, 9000, 32768, 70_000]
    prev: tuple = ()
    for end, (req,) in _ship(shipper, [worker], seq, ends):
        got = key_tokens(req.token_ids)
        assert isinstance(got, tuple)
        assert got == tuple(token_list(req.token_ids)) == tuple(seq.token_ids[:end])
        # extended by the new tokens: the earlier ints are the same objects
        assert all(a is b for a, b in zip(prev, got))
        prev = got


def test_a_shorter_prefix_asked_after_a_longer_one():
    copy = HeldTokens()
    copy.tokens.extend(array("i", range(5000)))
    assert copy.prefix(5000) == tuple(range(5000))
    assert copy.prefix(1234) == tuple(range(1234))
    assert copy.prefix(5000) is copy.prefix(5000)  # cached, not rebuilt


def test_a_reused_request_id_starts_a_new_copy():
    shipper, worker = TokenShipper(), WorkerTokens()
    a, b = _seq(3000, seed=1, sid=7), _seq(2000, seed=2, sid=7)
    list(_ship(shipper, [worker], a, [3000]))
    ((_, (req,)),) = list(_ship(shipper, [worker], b, [2000]))
    assert key_tokens(req.token_ids) == tuple(b.token_ids[:2000])


def test_plain_lists_pass_through():
    assert key_tokens([1, 2, 3]) == [1, 2, 3]
    shipped = ShippedTokens(0, 3, array("i", [1, 2, 3]))
    assert token_list(shipped.tokens) == [1, 2, 3]


def test_threads_asking_together_get_the_same_prefix():
    copy = HeldTokens()
    copy.tokens.extend(array("i", range(200_000)))
    ends = [random.Random(i).randrange(1, 200_000) for i in range(64)]
    got = {}

    def ask(e):
        got[e] = copy.prefix(e)

    ts = [threading.Thread(target=ask, args=(e,)) for e in ends]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    for e in ends:
        assert got[e] == tuple(range(e))


@dataclass(order=True, frozen=True)
class _TupleKey:
    """LMCache's `IPCCacheServerKey` while it held the tokens as a tuple of ints:
    a frozen dataclass whose tokens and range are its identity."""

    model_name: str
    world_size: int
    worker_id: int
    token_ids: tuple
    start: int
    end: int
    request_id: str = field(compare=False)


def test_keys_and_encoded_bytes_are_identical():
    """No LMCache needed: the key is built as `AtomMPWorkerAdapter._create_key`
    builds it (`tuple(spec.token_ids)`) and encoded with msgspec's msgpack
    encoder, which LMCache's `get_customized_encoder` wraps. The bare tuple and
    list encode alike too: one msgpack array of the same ints."""
    enc = msgspec.msgpack.Encoder()
    seq = _seq(40_000, seed=3)
    shipper, worker = TokenShipper(), WorkerTokens()
    for end, (req,) in _ship(shipper, [worker], seq, [1024, 8192, 8192, 40_000]):
        listed, keyed = token_list(req.token_ids), key_tokens(req.token_ids)
        assert isinstance(keyed, tuple)
        assert enc.encode(listed) == enc.encode(keyed)

        def key(tokens, end=end):
            return _TupleKey("kimi", 8, 3, tuple(tokens), end - 1024, end, "r")

        old, new = key(listed), key(keyed)
        assert old == new and hash(old) == hash(new)
        assert enc.encode(old) == enc.encode(new)


def _turn(shipper, worker, seq, end):
    ((_, (req,)),) = list(_ship(shipper, [worker], seq, [end]))
    return req


def _finish(shipper, worker, seq):
    shipper.drop(seq.id, seq)
    worker.resolve(SimpleNamespace(requests=[], token_drops=shipper.take_drops()))


def test_the_next_turn_starts_from_the_last_turns_tuple():
    shipper, worker = TokenShipper(), WorkerTokens()
    first = _seq(9000, seed=4, sid=1)
    req = _turn(shipper, worker, first, 8192)
    t1 = key_tokens(req.token_ids)
    _finish(shipper, worker, first)
    # next turn: the last prompt plus more tokens, a new request id
    nxt = SimpleNamespace(
        id=2, token_ids=first.token_ids + _seq(3000, seed=5).token_ids
    )
    req2 = _turn(shipper, worker, nxt, 11264)
    t2 = key_tokens(req2.token_ids)
    assert t2 == tuple(nxt.token_ids[:11264])
    assert t2[:8192] == t1
    assert worker._held[2]._prefix is t2
    # the last turn's ints themselves, not converted again
    assert all(a is b for a, b in zip(t1, t2))


@pytest.mark.parametrize("at", [0, 100, 4095])
def test_a_seed_that_is_not_a_prefix_is_not_used(at):
    shipper, worker = TokenShipper(), WorkerTokens()
    a = _seq(5000, seed=6, sid=1)
    key_tokens(_turn(shipper, worker, a, 4096).token_ids)
    _finish(shipper, worker, a)
    b = SimpleNamespace(id=2, token_ids=list(a.token_ids))
    b.token_ids[at] ^= 1  # differs inside the seed's range (first .. last)
    req = _turn(shipper, worker, b, 4096)
    assert key_tokens(req.token_ids) == tuple(b.token_ids[:4096])


def test_a_seed_longer_than_the_transfer_is_not_used():
    shipper, worker = TokenShipper(), WorkerTokens()
    a = _seq(9000, seed=7, sid=1)
    key_tokens(_turn(shipper, worker, a, 8192).token_ids)
    b = SimpleNamespace(
        id=2, token_ids=a.token_ids[:5000]
    )  # a subagent on a shorter prefix
    req = _turn(shipper, worker, b, 4096)
    assert key_tokens(req.token_ids) == tuple(a.token_ids[:4096])


def test_recent_copies_are_bounded():
    shipper, worker = TokenShipper(), WorkerTokens()
    for i in range(WorkerTokens.RECENT + 5):
        s = _seq(1100, seed=10 + i, sid=100 + i)
        key_tokens(_turn(shipper, worker, s, 1024).token_ids)
        _finish(shipper, worker, s)
    assert len(worker._recent) == WorkerTokens.RECENT
    assert not worker._held


@pytest.mark.parametrize("seed", range(6))
def test_keys_match_a_full_rebuild_over_random_conversations(seed):
    """Random multi-turn traffic on two workers: every key equals the whole
    prefix rebuilt from the request's tokens, element by element. Covers ends
    on and next to chunk boundaries, a preempted request asking a shorter
    prefix again before it grows, next turns that hit (or diverge inside) an
    earlier prefix, and reused request ids."""
    rng = random.Random(seed)
    shipper, workers = TokenShipper(), [WorkerTokens(), WorkerTokens()]
    chunk = 256
    history: list[list[int]] = [[]]
    live: dict[int, SimpleNamespace] = {}
    for _ in range(300):
        op = rng.random()
        if op < 0.25 or not live:
            # a new request: a next turn of an earlier prompt, sometimes changed
            # inside it, or under a reused id
            base = list(rng.choice(history))
            if base and rng.random() < 0.2:
                base[rng.randrange(len(base))] ^= 1
            tokens = base + [
                rng.randrange(163840) for _ in range(rng.randrange(1, 3000))
            ]
            sid = (
                rng.choice(list(live))
                if live and rng.random() < 0.1
                else rng.randrange(10**6)
            )
            live[sid] = SimpleNamespace(id=sid, token_ids=tokens, high=0)
            history.append(tokens)
        seq = live[rng.choice(list(live))]
        if op < 0.6:  # decode: the request grows
            seq.token_ids.extend(
                rng.randrange(163840) for _ in range(rng.randrange(1, 600))
            )
        n = len(seq.token_ids)
        if op < 0.75 and seq.high:  # preempted and resumed: a shorter prefix again
            end = rng.randrange(1, seq.high + 1)
        else:
            k = n // chunk
            end = rng.choice(
                [n, max(1, k * chunk), max(1, k * chunk - 1), min(n, k * chunk + 1)]
            )
        seq.high = max(seq.high, end)
        shipped = shipper.ship(seq, end)
        drops = shipper.take_drops()  # one metadata, as build_connector_meta
        want = tuple(seq.token_ids[:end])
        for w in workers:
            req = SimpleNamespace(req_id=seq.id, token_ids=shipped)
            w.resolve(SimpleNamespace(requests=[req], token_drops=drops))
            got = key_tokens(req.token_ids)
            assert len(got) == end
            assert got == want == tuple(token_list(req.token_ids))
        if rng.random() < 0.15:  # finished: its copy goes with the next one
            del live[seq.id]
            shipper.drop(seq.id, seq)


def test_a_copy_that_builds_no_key_drops_its_seeds_at_the_next_metadata():
    """A rank that does not submit a request's saves never asks its key: the
    seeds (other requests' tuples) go with the next metadata, not its life."""
    shipper, worker = TokenShipper(), WorkerTokens()
    a = _seq(5000, seed=8, sid=1)
    key_tokens(_turn(shipper, worker, a, 4096).token_ids)
    _finish(shipper, worker, a)
    b = SimpleNamespace(id=2, token_ids=a.token_ids + [1, 2, 3])
    req = _turn(shipper, worker, b, 5003)  # no key built for it this step
    assert worker._held[2]._seeds
    worker.resolve(SimpleNamespace(requests=[], token_drops=()))
    assert worker._held[2]._seeds == ()
    assert key_tokens(req.token_ids) == tuple(b.token_ids)
