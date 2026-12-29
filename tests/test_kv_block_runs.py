# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_KV_BLOCK_RUNS changes what the scheduler thread pays and nothing else.

Two `BlockManager`s, the switch off and on, get the same random requests over
pools of their own. After every operation everything they keep has to be equal:
the blocks with their ref counts, hashes and token records, the index, the
eviction order with its release times, the events, the change logs, the
checkpoint store, the block tables, and every call the UMBP service got with
its arguments and time stamp. A difference in any of these can end as one
prompt reading another prompt's KV.

CPU only, over the Python model of the UMBP L1 service (`test_umbp_l1_pool`).
"""

from __future__ import annotations

import array
import contextlib
import random
import time
from collections import Counter, deque
from collections.abc import Mapping
from types import SimpleNamespace

import pytest
from conftest import MockConfig
from test_umbp_l1_pool import FakeL1, make_pool

from atom.kv_transfer.disaggregation.base import KVConnectorSchedulerBase
from atom.kv_transfer.pool.umbp import pool as umbp_pool
from atom.kv_transfer.pool.umbp.pool import UmbpBlockPool, make_umbp_block_pool
from atom.kv_transfer.pool.umbp.settings import UmbpPoolSettings
from atom.model_engine import block_manager as bm_module
from atom.model_engine import block_pool as block_pool_module
from atom.model_engine import page_unit_checkpoint as checkpoint_module
from atom.model_engine import prefix_hash
from atom.model_engine.block_manager import BlockManager
from atom.model_engine.block_pool import BlockPool
from atom.model_engine.kv_block import Block
from atom.model_engine.page_unit_checkpoint import (
    PagedStateCheckpointCoordinator,
    PagedStateCheckpointSpec,
    PageUnitCheckpointStore,
)
from atom.model_engine.per_request_state import StateRebuild
from atom.model_engine.prefix_hash import chained_block_hashes, ship_prompt_hash_chain
from atom.model_engine.sequence import Sequence
from atom.model_engine.state_runtime import StateRuntime, StateTransfer

BLOCK = 4
LOOKAHEAD = 7
WINDOW = "dspark-window-v1:w12r4"
# What differs between the two sides by construction.
SWITCH = {"_block_runs", "block_runs", "_eviction_reporter"} | {
    "evict_runs",
    "evict_runs_by_block",
}
# How the pool under the manager is made: UMBP's share of it and the placement,
# or ATOM's own pool.
SHAPES = {
    "umbp": (1.0, "private"),
    "split": (0.5, "private"),
    "split_shared_first": (0.5, "shared"),
    "split_write_through": (0.5, "write_through"),
    "own": None,
}


class _Clock:
    """Time that moves by one a call, so equal calls give equal stamps."""

    def __init__(self):
        self.now = 0

    def __call__(self):
        self.now += 1
        return self.now


class _Consumer(KVConnectorSchedulerBase):
    """D's P/D consumer: a hit is kept, the state arrives whole."""

    def receive_rewrites_prefix(self, seq):
        return False

    def supplies_state(self, seq):
        return bool((seq.kv_transfer_params or {}).get("do_remote_prefill"))


_Consumer.__abstractmethods__ = frozenset()


class _Recorded:
    """The L1 client, with every call and its arguments kept."""

    def __init__(self, client):
        self._client, self.calls = client, []

    def __getattr__(self, name):
        method = getattr(self._client, name)

        def call(*args):
            self.calls.append((name, _freeze(args, {})))
            return method(*args)

        return call


def _freeze(x, names):
    """`x` as plain values that compare by content, dicts in their order.
    `names`: `id()`s of live sequences, which the checkpoint store keys by."""
    if x is None or isinstance(x, (str, bytes, bool, float)):
        return x
    if isinstance(x, int):
        return names.get(x, x)
    if isinstance(x, array.array):
        return (x.typecode, x.tobytes())
    if isinstance(x, Sequence):
        return ("seq", x.id)
    if isinstance(x, (set, frozenset)):
        return ("set", sorted(map(repr, (_freeze(i, names) for i in x))))
    if isinstance(x, Mapping):
        return [(_freeze(k, names), _freeze(v, names)) for k, v in x.items()]
    if isinstance(x, (list, tuple, deque)):
        return [_freeze(i, names) for i in x]
    if isinstance(x, Block):
        return _freeze(vars(x), names)
    if type(x).__module__.startswith("atom.") and not isinstance(
        x,
        (BlockManager, UmbpBlockPool, umbp_pool.UmbpL1Pool, BlockPool, _Consumer)
        + (PagedStateCheckpointCoordinator, PageUnitCheckpointStore),
    ):
        fields = getattr(x, "__dict__", None)
        if fields is None:  # a msgspec event or a slotted record
            return repr(x)
        return (type(x).__name__, _freeze(fields, names))
    return type(x).__name__


class Side:
    """One manager with a pool, a UMBP service and a clock of its own."""

    def __init__(self, monkeypatch, shape, num_blocks, events, runs, dcp=1):
        self.clock = _Clock()
        self.model = FakeL1()
        self.client = _Recorded(self.model)
        self.seqs: dict[int, Sequence] = {}
        self._patch = monkeypatch
        monkeypatch.setenv("ATOM_KV_BLOCK_RUNS", "1" if runs else "0")

        def l1_pool(config, settings, num_blocks, **kwargs):
            pool = make_pool(self.client, "rank", num_blocks, **kwargs)
            pool.shares_content = False
            return pool

        def umbp(config, num_blocks, *, on_evict, on_remap, **kwargs):
            ratio, placement = SHAPES[shape]
            return make_umbp_block_pool(
                config,
                UmbpPoolSettings(
                    address="unix:///unused",
                    fetch=False,
                    share_ratio=ratio,
                    placement=placement,
                ),
                num_blocks,
                on_evict=on_evict,
                on_remap=on_remap,
                reserve_null_block=kwargs["reserve_null_block"],
            )

        with self.turn(), monkeypatch.context() as m:
            m.setattr(umbp_pool, "make_umbp_l1_pool", l1_pool)
            if SHAPES[shape] is not None:
                m.setattr(bm_module, "make_block_pool", umbp)
            self.bm = BlockManager(
                MockConfig(
                    kv_cache_block_size=BLOCK,
                    num_kvcache_blocks=num_blocks,
                    decode_context_parallel_size=dcp,
                    enable_prefix_caching=True,
                    pool_entries={"state": 40},
                    max_num_seqs=32,
                    state_checkpoint_interval_tokens=-1,
                    state_rebuild=StateRebuild(tokens=16, resume_read_tokens=12),
                    kv_events_config=SimpleNamespace(enable=events),
                ),
                state_runtime=StateRuntime(
                    transfer=StateTransfer.copy(WINDOW),
                    checkpoint_spec=PagedStateCheckpointSpec(
                        10, 25, WINDOW, image_bytes=25
                    ),
                ),
                kv_connector=_Consumer(),
            )
        self.bm.draft_lookahead = LOOKAHEAD
        self.client.calls.clear()  # `attach` names a device of its own
        assert self.bm._block_runs is runs
        assert self.bm.kv_events_enabled == events

    @contextlib.contextmanager
    def turn(self):
        """This side's clock is everyone's."""
        with self._patch.context() as m:
            shim = SimpleNamespace(
                monotonic=self.clock,
                monotonic_ns=self.clock,
                perf_counter=time.perf_counter,
            )
            m.setattr(umbp_pool, "time", shim)
            m.setattr(bm_module, "monotonic", self.clock)
            m.setattr(checkpoint_module, "monotonic", self.clock)
            m.setattr(block_pool_module, "monotonic", self.clock)
            yield

    def state(self) -> dict:
        names = {id(s): ("seq", s.id) for s in self.seqs.values()}
        kept = {"bm": self.bm, "kv": self.bm.kv}
        if isinstance(self.bm.kv, UmbpBlockPool):
            kept |= {"private": self.bm.kv.private, "umbp": self.bm.kv.umbp}
        paged = self.bm.paged_state_checkpoints
        kept |= {"checkpoints": paged, "store": paged.store}
        kept |= {f"seq {s.id}": s for s in self.seqs.values()}
        out = {
            f"{part}.{name}": _freeze(value, names)
            for part, owner in kept.items()
            for name, value in vars(owner).items()
            if name not in SWITCH
        }
        out["service"] = _freeze(self.model.pools, names)
        out["calls"], self.client.calls = self.client.calls, []
        out["clock"] = self.clock.now
        return out


class Pair:
    """The switch off and on, given the same work."""

    def __init__(self, monkeypatch, shape="umbp", num_blocks=160, events=True, dcp=1):
        self.sides = [
            Side(monkeypatch, shape, num_blocks, events, runs, dcp)
            for runs in (False, True)
        ]
        self.next_id = 1000

    def new(self, tokens, *, remote=True, seed=-1, ship=None) -> int:
        """The same request on both sides; `ship` attaches its chain."""
        self.next_id += 1
        for side in self.sides:
            seq = Sequence(list(tokens), BLOCK, has_per_req_cache=True, id=self.next_id)
            seq.cache_seed = seed
            seq.kv_transfer_params = {"do_remote_prefill": True} if remote else {}
            if ship is not None:
                ship(seq)
            side.seqs[seq.id] = seq
        return self.next_id

    def seq(self, sid: int) -> Sequence:
        return self.sides[0].seqs[sid]

    def do(self, op, sid=None):
        """`op(bm, seq)` on both; the answers, what they raise and the whole
        state after it have to be equal. Returns the answer."""
        answers, states = [], []
        for side in self.sides:
            args = (side.bm,) if sid is None else (side.bm, side.seqs[sid])
            with side.turn():
                try:
                    answers.append(("returned", op(*args)))
                except (RuntimeError, AssertionError) as e:
                    answers.append(("raised", type(e).__name__, str(e)))
            states.append(side.state())
        assert _freeze(answers[0], {}) == _freeze(answers[1], {})
        off, on = states
        assert off.keys() == on.keys()
        differ = {k: (off[k], on[k]) for k in off if off[k] != on[k]}
        assert not differ, {k: tuple(map(repr, v)) for k, v in differ.items()}
        return answers[0][1:] if answers[0][0] == "raised" else answers[0][1]

    def drop(self, sid: int) -> None:
        for side in self.sides:
            del side.seqs[sid]


# --------------------------------- the work -------------------------------- #


def admit(bm, seq):
    hit = bm.can_allocate(seq)
    if hit < 0:
        return hit
    if not bm.allocate(seq, hit):
        bm.deallocate(seq)
        return -2
    if seq.kv_transfer_params.get("do_remote_prefill"):
        seq.kv_transfer_params["do_remote_prefill"] = False
    return hit


def land(bm, seq):
    taken = bm.register_received_prefix(seq)
    seq.num_cached_tokens = seq.num_prompt_tokens
    return taken


def prefill(bm, seq):
    """Forward what is not cached, cut where the checkpoints say, as a request
    does whose KV no producer sends (a preempted one comes back this way)."""
    images = len(bm.take_state_maintenance_ops().checkpoint_stores)
    while seq.num_cached_tokens < seq.num_tokens:
        start = seq.num_cached_tokens
        end = bm.checkpoint_cut(seq, start, seq.num_tokens) or seq.num_tokens
        bm.hash_blocks(seq, end - start, start_tokens=start)
        seq.num_cached_tokens = end
        bm.complete_previous_state_batch()
        images += len(bm.take_state_maintenance_ops().checkpoint_stores)
    bm.complete_previous_state_batch()
    return images


def decode(new_tokens):
    def op(bm, seq):
        if not bm._has_page_units(bm.append_blocks_needed(seq, 1, LOOKAHEAD)):
            return False
        bm.may_append(seq, 1, lookahead=LOOKAHEAD)
        for token in new_tokens:
            seq.append_token(token)
        bm.hash_decode_blocks(
            seq, seq.num_tokens - 1, next_forward_tokens=8, snapshot_step=0
        )
        return True

    return op


def release(bm, seq):
    bm.deallocate(seq)


# ------------------------------ shipped chains ----------------------------- #


def _fits(seq):
    ship_prompt_hash_chain(seq, BLOCK)


def _other_seed(seq):
    seed, seq.cache_seed = seq.cache_seed, 77
    ship_prompt_hash_chain(seq, BLOCK)
    seq.cache_seed = seed


def _other_block_size(seq):
    ship_prompt_hash_chain(seq, BLOCK // 2)


def _altered_tokens(seq):
    """Minted from a prompt that differs in one token."""
    kept = seq.token_ids[0]
    seq.token_ids[0] = kept + 1
    ship_prompt_hash_chain(seq, BLOCK)
    seq.token_ids[0] = kept


def _wrong_link(seq):
    """One wrong link the adoption check does not sample."""
    ship_prompt_hash_chain(seq, BLOCK)
    chain = seq.prompt_hash_chain
    n = len(chain.hashes)
    inner = [i for i in range(n) if i not in (0, n // 2, n - 1)]
    if inner:
        chain.hashes[inner[len(inner) // 3]] ^= 1


CHAINS = {
    "fits": _fits,
    "none": None,
    "other_seed": _other_seed,
    "other_block_size": _other_block_size,
    "altered_tokens": _altered_tokens,
    "wrong_link": _wrong_link,
}


def _weaken_hashes(monkeypatch, values):
    """Token hashes of few values: different blocks collide."""
    strong = prefix_hash._xxh64
    monkeypatch.setattr(prefix_hash, "_xxh64", lambda raw: strong(raw) % values)


def _random_work(monkeypatch, shape, seed, steps, seen):
    rnd = random.Random(seed)
    weak = seed % 4 == 3
    if weak:
        _weaken_hashes(monkeypatch, 1201)
    pair = Pair(
        monkeypatch, shape, num_blocks=rnd.choice((90, 160)), events=seed % 2 == 0
    )
    vocabulary = 3 if weak else 50
    prompts = [
        [rnd.randrange(vocabulary) for _ in range(rnd.randrange(4, 60))]
        for _ in range(4)
    ]
    received, running, preempted = [], [], []

    def prompt():
        # An earlier prompt, or a part of one, and mostly a tail of its own:
        # shared prefixes, and last blocks of any length.
        shared = rnd.choice(prompts)
        shared = shared[: rnd.randrange(1, len(shared) + 1)]
        tail = [rnd.randrange(vocabulary) for _ in range(rnd.randrange(0, 40))]
        prompts.append((shared + tail)[:200])
        del prompts[:-14]
        return prompts[-1]

    for _ in range(steps):
        r = rnd.random()
        if r < 0.34:
            again = bool(preempted) and rnd.random() < 0.5
            if again:
                sid = preempted.pop(rnd.randrange(len(preempted)))
            else:
                chain = rnd.choice([*CHAINS, "fits", "fits"])
                sid = pair.new(
                    prompt(),
                    remote=rnd.random() < 0.75,
                    seed=rnd.randrange(1 << 60) if rnd.random() < 0.1 else -1,
                    ship=CHAINS[chain],
                )
                seen[f"chain {chain}"] += 1
            remote = not again and pair.seq(sid).kv_transfer_params != {}
            hit = pair.do(admit, sid)
            if isinstance(hit, int) and hit >= 0:
                seen["readmitted" if again else "admitted"] += 1
                seen["hit"] += hit > 0
                if remote:
                    received.append(sid)
                else:
                    seen["image"] += bool(pair.do(prefill, sid))
                    running.append(sid)
            else:
                seen["refused"] += 1
                if not isinstance(hit, int):
                    pair.do(release, sid)
                pair.drop(sid)
        elif r < 0.55 and received:
            sid = received.pop(rnd.randrange(len(received)))
            taken = pair.do(land, sid)
            if isinstance(taken, int):
                running.append(sid)
                blocks = [
                    pair.sides[0].bm.kv.block(b) for b in pair.seq(sid).block_table
                ]
                seen["landed"] += 1
                seen["landed beside its content"] += taken > 0 and any(
                    not b.received for b in blocks[:taken]
                )
            else:
                assert "Hash collision" in taken[1]
                seen["collision"] += 1
                pair.do(release, sid)
                pair.drop(sid)
        elif r < 0.72 and running:
            sid = rnd.choice(running)
            for _ in range(rnd.randrange(1, 6)):
                tokens = [rnd.randrange(vocabulary) for _ in range(4)]
                if not pair.do(decode(tokens), sid):
                    break
                seen["decoded"] += 1
        elif r < 0.84 and running:
            sid = running.pop(rnd.randrange(len(running)))
            prompts.append(list(pair.seq(sid).token_ids)[:150])
            pair.do(release, sid)
            pair.drop(sid)
            seen["finished"] += 1
        elif r < 0.90 and running:
            sid = running.pop(rnd.randrange(len(running)))
            pair.do(release, sid)
            preempted.append(sid)
            seen["preempted"] += 1
        elif r < 0.93 and received:
            sid = received.pop(rnd.randrange(len(received)))
            pair.do(release, sid)
            pair.drop(sid)
            seen["aborted"] += 1
        elif r < 0.97:
            pair.do(lambda bm: bm.kv.flush())
        elif r < 0.975:
            pair.do(lambda bm: bm.clear_cache())
            seen["cleared"] += 1
        else:
            seen["events"] += bool(pair.do(lambda bm: bm.take_events()))
    evicted = {side.bm.kv.blocks_evicted for side in pair.sides}
    assert len(evicted) == 1
    seen["evicted"] += evicted.pop()


@pytest.fixture
def run_calls(monkeypatch):
    """How much went through the calls the switch adds."""
    seen = Counter()
    record = BlockManager._record_evicted_run
    take = umbp_pool.UmbpL1Pool.take_prepared
    publish = umbp_pool.UmbpL1Pool.publish_received
    free = umbp_pool.UmbpL1Pool.free_many

    def record_evicted_run(self, hashes):
        seen["evicted"] += len(hashes)
        record(self, hashes)

    def take_prepared(self, count):
        ids = take(self, count)
        seen["taken"] += len(ids)
        return ids

    def publish_received(self, block_ids, *args):
        seen["published"] += len(block_ids)
        return publish(self, block_ids, *args)

    def free_many(self, block_ids):
        seen["freed"] += len(block_ids)
        free(self, block_ids)

    monkeypatch.setattr(BlockManager, "_record_evicted_run", record_evicted_run)
    monkeypatch.setattr(umbp_pool.UmbpL1Pool, "take_prepared", take_prepared)
    monkeypatch.setattr(umbp_pool.UmbpL1Pool, "publish_received", publish_received)
    monkeypatch.setattr(umbp_pool.UmbpL1Pool, "free_many", free_many)
    return seen


@pytest.mark.parametrize("shape", SHAPES)
def test_random_work_leaves_the_same_state(monkeypatch, run_calls, shape):
    seen = Counter()
    for seed in range(12 if shape == "umbp" else 4):
        with monkeypatch.context() as m:
            _random_work(m, shape, seed, steps=200, seen=seen)
    wanted = {f"chain {name}" for name in CHAINS} | {
        "admitted",
        "readmitted",
        "hit",
        "landed",
        "landed beside its content",
        "collision",
        "decoded",
        "finished",
        "preempted",
        "aborted",
        "image",
        "events",
        "evicted",
    }
    assert not {name for name in wanted if not seen[name]}, seen
    if shape == "umbp":
        assert min(run_calls[k] for k in ("evicted", "taken", "published", "freed"))
    else:
        # Block by block, whoever else has a part of it. A release goes in runs
        # whatever the switch says.
        assert not {k for k in run_calls if k != "freed"}


@pytest.mark.parametrize("dcp", [1, 2, 4])
@pytest.mark.parametrize("chain", CHAINS)
def test_what_a_landing_publishes_is_the_hash_of_what_it_holds(monkeypatch, chain, dcp):
    """Whatever chain came with the request, a block is indexed under the hash
    of its own tokens and those before it, and records just these tokens.
    Under DCP a table entry spans `dcp` blocks of tokens."""
    pair = Pair(monkeypatch, dcp=dcp)
    size = BLOCK * dcp
    tokens = [7 * i % 50 for i in range(size * 9 + 3)]
    sid = pair.new(tokens, ship=CHAINS[chain])
    assert pair.do(admit, sid) == 0
    assert pair.do(land, sid) == 9
    for side in pair.sides:
        kv, table = side.bm.kv, side.seqs[sid].block_table
        true = chained_block_hashes(array.array("i", tokens), size, 0, 9, -1)
        assert [kv.block(b).hash for b in table[:9]] == true
        assert [kv.lookup(h) for h in true] == list(table[:9])
        for i, b in enumerate(table[:9]):
            assert list(kv.block(b).token_ids) == tokens[i * size : (i + 1) * size]
            assert kv.block(b).received
        # The partial last block stays unnamed.
        assert kv.block(table[9]).hash == -1 and not kv.block(table[9]).token_ids


def test_a_collision_stops_a_landing_at_the_same_block(monkeypatch):
    """Two prompts whose third blocks hash alike: the second is refused there,
    with the two blocks before it published."""
    pair = Pair(monkeypatch)
    first, second = [1] * BLOCK * 4, [2] * BLOCK * 4
    strong = prefix_hash._xxh64
    third = strong(
        prefix_hash.block_hash(
            array.array("i", second[: BLOCK * 2][BLOCK:]),
            prefix_hash.block_hash(array.array("i", second[:BLOCK])),
        ).to_bytes(8, "little")
        + prefix_hash._token_bytes(second[:BLOCK])
    )
    indexed = chained_block_hashes(array.array("i", first), BLOCK, 0, 1, -1)[0]
    monkeypatch.setattr(
        prefix_hash,
        "_xxh64",
        lambda raw: indexed if strong(raw) == third else strong(raw),
    )
    a = pair.new(first)
    assert pair.do(admit, a) == 0 and pair.do(land, a) == 4
    b = pair.new(second)
    assert pair.do(admit, b) == 0
    kind, message = pair.do(land, b)
    table = pair.seq(b).block_table
    assert kind == "RuntimeError" and f"block={table[2]} " in message
    for side in pair.sides:
        hashes = [side.bm.kv.block(i).hash for i in side.seqs[b].block_table]
        assert -1 not in hashes[:2] and hashes[2:] == [-1, -1]
    pair.do(release, b)


def test_a_landing_over_blocks_that_name_other_content(monkeypatch):
    """A second receive into the same blocks: the old content leaves the index,
    also after a clear that left the held blocks their names."""
    pair = Pair(monkeypatch)
    sid = pair.new(range(BLOCK * 6 + 1))
    assert pair.do(admit, sid) == 0 and pair.do(land, sid) == 6
    old = pair.sides[0].bm.kv.block(pair.seq(sid).block_table[1]).hash
    for side in pair.sides:
        side.seqs[sid].token_ids[BLOCK] += 1  # the second block and all after
        side.seqs[sid].num_cached_tokens = 0
    assert pair.do(land, sid) == 6
    for side in pair.sides:
        assert side.bm.kv.lookup(old) == -1 and side.bm.kv.num_indexed == 6
        side.seqs[sid].num_cached_tokens = 0
    pair.do(lambda bm: bm.clear_cache())
    assert pair.do(land, sid) == 6
    assert all(side.bm.kv.num_indexed == 6 for side in pair.sides)
    pair.do(release, sid)


def test_a_grant_that_evicts_image_units_among_kv(monkeypatch, run_calls):
    """Checkpoint images kept in the pool's slots (`spill_units`) go in the
    same grant as cached KV, under keys the manager must not hear of."""
    pair = Pair(monkeypatch, num_blocks=40)

    def receive(first, blocks):
        sid = pair.new(range(first, first + blocks * BLOCK))
        assert pair.do(admit, sid) == 0 and pair.do(land, sid) == blocks
        pair.do(release, sid)
        pair.drop(sid)

    def spill(bm):
        ids = bm.kv.reserve_units(3, "image")
        return ids, bm.kv.spill_units(ids, "image", [91, 92, 93])

    receive(1000, 10)
    assert pair.do(spill)[1]
    receive(2000, 20)
    receive(3000, 25)  # takes the first prompt's blocks, the image, and more
    for side in pair.sides:
        assert side.bm.kv.umbp.image_units_evicted == 3
        assert side.bm.kv.blocks_evicted == side.bm.total_evicted_blocks > 10
    receive(4000, 30)  # KV alone again
    assert run_calls["evicted"]


def test_an_ask_in_flight_hears_of_every_block_that_changes(monkeypatch):
    """ATOM_POOL_ASK_ASYNC: blocks claimed, published or released while UMBP
    answers are noted for the ask, and those it may take stay out of reach."""
    pair = Pair(monkeypatch)
    first = pair.new(range(BLOCK * 8))
    assert pair.do(admit, first) == 0 and pair.do(land, first) == 8
    pair.do(release, first)
    asks = [SimpleNamespace(touched={}) for _ in pair.sides]
    for side, ask in zip(pair.sides, asks):
        side.bm.kv.umbp._asks["someone"] = ask
        side.bm.kv.umbp._reserving = 5
    second = pair.new([*range(BLOCK * 6), *range(500, 521)])
    assert pair.do(admit, second) == 6 and pair.do(land, second) == 5
    assert len(asks[0].touched) == 11
    pair.do(release, second)  # its last block, never published, among them
    assert list(asks[0].touched.items()) == list(asks[1].touched.items())
    assert len(asks[0].touched) == 12


def test_an_ask_that_only_probes_does_not_stop_the_runs(monkeypatch, run_calls):
    """ATOM_POOL_ASK_PROBE_ONLY: an ask in flight took nothing and hears of
    nothing, so the runs go on beside it, with the same outcome."""
    pair = Pair(monkeypatch, num_blocks=40)
    ask = SimpleNamespace(touched={})
    for side in pair.sides:
        side.bm.kv.umbp._probe_only = True
        side.bm.kv.umbp._asks["someone"] = ask
    for start in (0, 1000, 2000):  # the later ones evict the first
        sid = pair.new(range(start, start + BLOCK * 18 + 1))
        assert pair.do(admit, sid) == 0 and pair.do(land, sid) == 18
        again = pair.new([*range(start, start + BLOCK * 10), *range(5000, 5009)])
        assert pair.do(admit, again) == 10 and pair.do(land, again) == 2
        pair.do(release, sid)
        pair.do(release, again)
    assert not ask.touched
    assert min(run_calls[k] for k in ("evicted", "taken", "published", "freed"))


def test_blocks_an_ask_may_take_are_not_handed_out(monkeypatch):
    """Granted blocks at hand while asks in flight may take as many as are
    free: the admission is refused, as block by block."""
    pair = Pair(monkeypatch, num_blocks=40)
    first = pair.new(range(BLOCK * 4))
    assert pair.do(admit, first) == 0
    for side in pair.sides:
        assert len(side.bm.kv.umbp._stash) >= 2
        side.bm.kv.umbp._reserving = 40
    second = pair.new(range(900, 900 + BLOCK * 2))
    kind, message = pair.do(lambda bm, seq: bm.allocate(seq, 0), second)
    assert kind == "AssertionError" and "No PAGE unit" in message


def test_a_landing_into_a_block_umbp_still_saves_is_refused(monkeypatch):
    """ATOM_UMBP_RESERVE: a block whose old bytes are not out yet is never
    published, wherever in the run it stands."""
    pair = Pair(monkeypatch)
    sid = pair.new(range(BLOCK * 5))
    assert pair.do(admit, sid) == 0
    for side in pair.sides:
        side.bm.kv.umbp._reservation_for[side.seqs[sid].block_table[3]] = 7
    kind, message = pair.do(land, sid)
    assert kind == "RuntimeError" and "unfenced reserved slot" in message
    assert all(side.bm.kv.num_indexed == 3 for side in pair.sides)


@pytest.mark.parametrize("filed", ["_pending", "_staged", "_pending_by_hash"])
def test_an_eviction_takes_back_an_image_not_ready_yet(monkeypatch, run_calls, filed):
    """An image only planned, staged or still being copied goes with the hash
    it was filed under."""
    pair = Pair(monkeypatch, num_blocks=40)
    first = pair.new(range(BLOCK * 6))
    assert pair.do(admit, first) == 0 and pair.do(land, first) == 6
    h = pair.sides[0].bm.kv.block(pair.seq(first).block_table[4]).hash
    pair.do(release, first)
    kept = []
    for side in pair.sides:
        paged = side.bm.paged_state_checkpoints
        if filed == "_pending_by_hash":
            kept.append(paged.store._pending_by_hash)
            kept[-1][h] = 12345
        else:
            kept.append(getattr(paged, filed))
            kept[-1][("someone", h)] = (0, h)
    second = pair.new(range(900, 900 + BLOCK * 36))
    assert pair.do(admit, second) == 0
    assert pair.sides[0].bm.kv.lookup(h) == -1
    assert not any(kept) and not run_calls["evicted"]


def test_an_eviction_umbp_reports_otherwise_is_an_error(monkeypatch):
    """As many keys as this view lost, one of them another: the two views
    differ, and serving on would hand out a block that holds other content."""
    pair = Pair(monkeypatch, num_blocks=40)
    first = pair.new(range(BLOCK * 6))
    assert pair.do(admit, first) == 0 and pair.do(land, first) == 6
    pair.do(release, first)
    for side in pair.sides:

        def allocate(*args, grant=side.model.allocate):
            slots, evicted = grant(*args)
            return slots, [*evicted[:-1], b"\7" * 8] if evicted else evicted

        side.model.allocate = allocate
    second = pair.new(range(900, 900 + BLOCK * 36))
    kind, message = pair.do(admit, second)
    assert kind == "RuntimeError" and "diverged" in message


def test_blocks_the_release_must_refuse_stay_refused(monkeypatch):
    """A raw unit of an image, or a block a fetch still writes, in a run."""
    pair = Pair(monkeypatch)
    sid = pair.new(range(20))
    pair.do(admit, sid)
    for side in pair.sides:
        table = side.seqs[sid].block_table
        side.bm.kv.umbp._raw_unit_owner[table[2]] = ("someone", 0)
    kind, message = pair.do(release, sid)
    assert kind == "AssertionError" and "reserved raw unit" in message


def test_the_eviction_counters_tell_the_two_paths_apart(monkeypatch):
    """One pass while no hash names an image, block by block while one does."""
    for image in (False, True):
        pair = Pair(monkeypatch, num_blocks=40)
        first = pair.new(range(BLOCK * 6))
        assert pair.do(admit, first) == 0 and pair.do(land, first) == 6
        h = pair.sides[0].bm.kv.block(pair.seq(first).block_table[4]).hash
        pair.do(release, first)
        if image:
            for side in pair.sides:
                side.bm.paged_state_checkpoints._pending[("someone", h)] = (0, h)
        assert pair.do(admit, pair.new(range(900, 900 + BLOCK * 36))) == 0
        off, on = (side.bm.kv.umbp.eviction_stats() for side in pair.sides)
        assert "evict_runs" not in off  # the switch off reports what it did
        assert (on["evict_runs_by_block"] > 0) is image
        assert on["evict_runs"] > 0 or image


def test_a_refused_run_changes_nothing(monkeypatch):
    """The checks of a run come before its first change."""
    pair = Pair(monkeypatch)
    pool = pair.sides[1].bm.kv.umbp
    a = pair.new(range(BLOCK * 5))
    pair.do(admit, a)
    assert pool._stash
    pool.blocks[pool._stash[-1]].ref_count = 1  # a fault from elsewhere
    stash, used = list(pool._stash), set(pool._used)
    with pytest.raises(AssertionError):
        pool.take_prepared(len(stash))
    assert list(pool._stash) == stash and pool._used == used
