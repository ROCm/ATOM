# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""One decode rank's chunked receive from an eight-stage prefill, in the layout of a
hybrid model with an FP4 sparse-attention index: MLA pages, the index's key and scale
planes, and per-request state that is a slot of its own.

What is reserved and when, what each stage is asked for, what it writes when, what ends
the wait; and what becomes of the pages and the slot when the transfer fails or the
client leaves, before and after the first bytes. CPU only: real schedulers' and workers'
code over arrays that stand for the GPUs' memory."""

import ctypes
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import msgpack
import numpy as np
import pytest
from conftest import MockConfig
from test_pd_chunked_transfer import (
    decode_worker,
    dispatch,
    mc,
    post_write_requests,
    producer,
    publish,
)
from test_pd_early_handoff import d_params, make_scheduler_connector
from wait_helpers import wait_until

from atom.kv_transfer.disaggregation.types import (
    INDEX_CACHE_FP4_PREFIX,
    MLA_KV_ROLE,
    ConnectorMetadata,
)
from atom.model_engine.scheduler import KV_NOT_ARRIVED, ScheduledBatchOutput, Scheduler
from atom.sampling_params import SamplingParams

STAGES, BLOCK = 8, 4
SPARSE, RECURRENT = 2, 3  # layers of each kind a stage holds
P_BLOCKS, D_BLOCKS, SLOTS = 40, 40, 4
# Bytes a page of each plane, and a slot of the recurrent state, have here.
KV, KEYS, SCALES, STATE = 24, 8, 2, 48
HANDOFF = {
    "first_token_id": 42,
    "draft_token_ids": [43, 44],
    "prefix_cache_hit_tokens": 8,
}


def _planes(layers, blocks, fill):
    """The paged planes of `layers` sparse layers: MLA rows, then the index's keys,
    then its scales, as the attention builder registers them."""
    rng = np.random.default_rng(fill) if fill else None
    planes = []
    for width in (KV, KEYS, SCALES):
        shape = (layers, blocks, width)
        planes.append(
            rng.integers(1, 255, shape, dtype=np.uint8)
            if fill
            else np.zeros(shape, dtype=np.uint8)
        )
    return planes


def _regions(arrays):
    """(base address, bytes a unit) of each layer of each array."""
    return [
        (layer.ctypes.data, layer.strides[0]) for array in arrays for layer in array
    ]


def _roles(layers):
    return (
        [MLA_KV_ROLE] * layers
        + [f"{INDEX_CACHE_FP4_PREFIX}keys"] * layers
        + [f"{INDEX_CACHE_FP4_PREFIX}scales"] * layers
    )


class Pair:
    """Eight prefill stages' workers and one decode rank: its scheduler, its worker."""

    def __init__(self, monkeypatch, seq_factory):
        self.monkeypatch, self.seq_factory = monkeypatch, seq_factory
        layers = STAGES * SPARSE
        self.stages, self.sent, self.p_planes, self.p_state = [], [], [], []
        for rank in range(STAGES):
            stage, *_ = producer(rank, STAGES)
            planes = _planes(SPARSE, P_BLOCKS, fill=rank + 1)
            state = np.random.default_rng(100 + rank).integers(
                1, 255, (RECURRENT, SLOTS, STATE), dtype=np.uint8
            )
            first = rank * SPARSE
            stage.__dict__.update(
                _block_regions=_regions(planes),
                _per_block_bytes_list=[bpb for _, bpb in _regions(planes)],
                _block_region_roles=_roles(SPARSE),
                _block_region_consumer_indices=[
                    plane * layers + first + layer
                    for plane in range(3)
                    for layer in range(SPARSE)
                ],
                _has_slot_regions=True,
                _slot_regions=_regions([state]),
                _slot_region_consumer_indices=[
                    rank * RECURRENT + layer for layer in range(RECURRENT)
                ],
                _slot_region_tp_segments=None,
                _slot_region_tp_replicated=None,
                _has_draft_ring=False,
                _fp4_index_layout=True,
                _gather_slot=None,
                _ack_write_request=lambda data: None,
            )
            stage._chunked_prefills.clear()
            stage._chunked_local_ids.clear()
            stage._notify_transfer_result = self._reports(rank)
            self.stages.append(stage)
            self.p_planes.append(planes)
            self.p_state.append(state)

        self.d_planes = _planes(layers, D_BLOCKS, fill=0)
        self.d_state = np.zeros((STAGES * RECURRENT, SLOTS, STATE), dtype=np.uint8)
        self.d = decode_worker((ctypes.c_ubyte * 4)())
        self.d.__dict__.update(
            _block_regions=_regions(self.d_planes),
            _block_region_roles=_roles(layers),
            _has_slot_regions=True,
            _slot_regions=_regions([self.d_state]),
            _staging_pool_size=0,
            _staging_slot_bytes=0,
            _has_draft_ring=False,
            _fp4_index_layout=True,
            _verify_producer=lambda addr: None,
        )
        self.asked = []
        self.d._send_on_socket = lambda addr, parts: self.asked.append(
            (int(addr.rsplit(":", 1)[1]) - 6301, msgpack.loads(parts[1]))
        )
        self.sched = Scheduler(
            MockConfig(
                num_kvcache_blocks=D_BLOCKS,
                max_num_seqs=2,
                enable_prefix_caching=True,
                pool_entries={"state": SLOTS},
                pool_entries_per_req={"state": 1},
            )
        )
        self.sched.kv_connector = make_scheduler_connector(
            monkeypatch, False, early=True
        )
        self.sched.block_manager._kv_connector = self.sched.kv_connector

    def _reports(self, rank):
        def report(data, *, success, started_writes=None):
            posted = self.stages[rank]._send_transfer.posted
            self.sent.append((rank, success))
            self.d._record_write_done(
                data["request_id"],
                rank,
                0,
                data["write_nonce"],
                success=success,
                handoff=data.get("prefill_handoff"),
                started_writes=not success
                and (posted if started_writes is None else started_writes),
            )

        return report

    # ------------------------------------------------------------- the decode

    def receive(self, name, prompt):
        """Decode takes the request the router relayed from prefill's early answer."""
        params = d_params(name) | {"remote_pp_size": STAGES}
        seq = self.seq_factory(
            prompt,
            sampling_params=SamplingParams(max_tokens=2, ignore_eos=True),
            kv_transfer_params=params,
            has_per_req_cache=True,
        )
        self.sched.add(seq)
        batch, seqs = self.sched.schedule()
        assert not seqs
        self.asked.clear()
        self.d.start_load_kv(batch.connector_meta_output)
        post_write_requests(self.d, self.monkeypatch)
        return seq

    def deliver(self, stages=range(STAGES)):
        """The write requests reach these stages' listeners."""
        for stage, request in list(self.asked):
            if stage in stages:
                self.asked.remove((stage, request))
                dispatch(self.stages[stage], request)

    def step(self):
        """One engine step on decode: its reports, a pass, its forward."""
        self.sched._update_from_kv_xfer_finished(self.d.get_finished())
        out = self.sched.schedule()
        if out is None or not out[1]:
            return []
        batch, seqs = out
        ids = list(seqs)
        self.sched.postprocess(
            list(seqs.values()),
            ScheduledBatchOutput(ids, [(7,)] * len(ids), None, None, None),
            batch=batch,
        )
        return ids

    # ------------------------------------------------------------ the prefill

    def prefill(self, name, prompt, blocks, slot):
        """Every stage hears of the source's allocation."""
        meta = ConnectorMetadata()
        meta.add_new_req_to_save(
            name,
            blocks,
            {
                "transfer_id": name,
                "chunked_transfer": True,
                "num_prompt_tokens": len(prompt),
                "local_slot_index": slot,
                "prompt_digest": mc.hashlib.sha256(
                    np.asarray(prompt, dtype="<i4").tobytes()
                ).hexdigest(),
            },
        )
        for stage in self.stages:
            stage.start_load_kv(meta)

    def computed(self, name, stage, tokens):
        """A pass that brings the prompt to `tokens` has ended on this stage."""
        publish(self.stages[stage]._chunked_prefills[name], tokens)
        self.stages[stage]._dispatch_ready_chunked_requests()

    def ended(self, name, stage, slot):
        self.stages[stage]._chunked_prefills[name].finish(HANDOFF, slot_index=slot)

    def cancelled(self, name):
        """The router told prefill that nobody waits for this request."""
        meta = ConnectorMetadata()
        meta.add_new_req_to_save(
            name, [], {"transfer_id": name, "chunked_transfer": True}
        )
        meta.reqs_to_save[name].prefill_aborted = True
        for stage in self.stages:
            stage.start_load_kv(meta)

    def written(self, stage):
        """Wait for the next write of this stage; the bytes it moved."""
        _, _, sizes = self.stages[stage].transfer_engine.writes.get(timeout=5)
        return sum(sizes)

    def pages(self, stage, p_blocks, d_blocks):
        """Whether decode's blocks hold this stage's part of prefill's."""
        first = stage * SPARSE
        return all(
            np.array_equal(d[first : first + SPARSE, d_blocks], p[:, p_blocks])
            for p, d in zip(self.p_planes[stage], self.d_planes)
        )


@pytest.fixture
def pair(monkeypatch, seq_factory):
    monkeypatch.setenv("ATOM_PD_FAILED_WRITE_HOLD_S", "60")
    clock = SimpleNamespace(skew=0.0)
    now = mc.time.monotonic
    monkeypatch.setattr(mc.time, "monotonic", lambda: now() + clock.skew)
    pair = Pair(monkeypatch, seq_factory)
    pair.clock = clock
    pools = []
    for stage in pair.stages:
        pools.append(ThreadPoolExecutor(1))
        stage._send_executor = pools[-1]
    yield pair
    for pool in pools:
        pool.shutdown(wait=True)


PAGE_BYTES = SPARSE * (KV + KEYS + SCALES)  # a page of one stage's layers


def test_every_stage_sends_each_page_as_it_is_computed_and_the_state_last(pair):
    prompt = list(range(12))
    seq = pair.receive("turn-1", prompt)
    # Before a byte moves: pages for the whole prompt, a state slot and a place.
    blocks, slot = list(seq.block_table), seq.state_slot
    assert len(blocks) == 3 and slot >= 0 and pair.sched._num_parked_remote_kv == 1
    # Every stage is asked for the same: the destination of each page and of the state.
    # It names no source: each stage has the block table from the head.
    assert [stage for stage, _ in pair.asked] == list(range(STAGES))
    requests = [request for _, request in pair.asked]
    assert all(request == requests[0] for request in requests)
    asked = requests[0]
    assert asked["chunked_transfer"] and asked["transfer_id"] == "turn-1"
    assert (asked["dst_block_ids"], asked["num_computed_blocks"]) == (blocks, 0)
    assert (asked["src_block_ids"], asked["src_slot_index"]) == ([], -1)
    assert asked["dst_slot_index"] == slot
    assert len(asked["consumer_block_base_addrs_fp4"]) == 3 * STAGES * SPARSE
    assert len(asked["consumer_slot_base_addrs"]) == STAGES * RECURRENT

    source = [5, 1, 8]
    pair.prefill("turn-1", prompt, source, slot=2)
    pair.deliver()
    for stage in range(STAGES):  # the first pass, 8 tokens
        assert not pair.d_planes[0][stage * SPARSE].any()
        pair.computed("turn-1", stage, 8)
        assert pair.written(stage) == 2 * PAGE_BYTES
        assert pair.pages(stage, source[:2], blocks[:2])
    for stage in range(STAGES):  # the one that ends the prompt
        pair.computed("turn-1", stage, 12)
        assert pair.written(stage) == PAGE_BYTES
        assert pair.pages(stage, source, blocks)
    assert not pair.d_state.any() and not pair.sent and pair.step() == []

    for stage in range(STAGES):
        assert pair.step() == []  # the wait is for every stage
        pair.ended("turn-1", stage, slot=2)
        assert pair.written(stage) == RECURRENT * STATE
        wait_until(lambda n=stage + 1: len(pair.sent) == n, "a write-done")
    assert pair.step() == [seq.id]
    assert seq.output_tokens[0] == 42  # it came with the state, not with the answer
    state = np.concatenate([part[:, 2] for part in pair.p_state])
    assert np.array_equal(pair.d_state[:, slot], state)
    others = [other for other in range(SLOTS) if other != slot]
    assert not pair.d_state[:, others].any()
    assert not np.delete(pair.d_planes[0], blocks, axis=1).any()


def test_the_next_turn_asks_only_for_what_this_rank_does_not_hold(pair):
    first = list(range(12))
    seq = pair.receive("turn-1", first)
    held = list(seq.block_table)
    pair.prefill("turn-1", first, [5, 1, 8], slot=0)
    pair.deliver()
    for stage in range(STAGES):
        pair.computed("turn-1", stage, 12)
        pair.ended("turn-1", stage, slot=0)
    wait_until(lambda: len(pair.sent) == STAGES, "the first turn")
    assert pair.step() == [seq.id]
    before = [plane[:, held].copy() for plane in pair.d_planes]

    second = first + [42, 7] + list(range(50, 57))  # 21 tokens
    follow = pair.receive("turn-2", second)
    asked = pair.asked[0][1]
    # Its first three pages are here. The state is not: it comes whole.
    assert list(follow.block_table)[:3] == held
    assert asked["num_computed_blocks"] == 3
    assert asked["dst_block_ids"] == list(follow.block_table)[3:]
    source = [11, 12, 13, 21, 22, 23]
    pair.prefill("turn-2", second, source, slot=1)
    pair.deliver()
    for stage in range(STAGES):
        while not pair.stages[stage].transfer_engine.writes.empty():
            pair.stages[stage].transfer_engine.writes.get_nowait()
        # Prefill had 16 tokens of it in its own cache: they leave with the first pass.
        pair.computed("turn-2", stage, 21)
        assert pair.written(stage) == 3 * PAGE_BYTES
        assert pair.pages(stage, source[3:], list(follow.block_table)[3:])
        pair.ended("turn-2", stage, slot=1)
    wait_until(lambda: len(pair.sent) == 2 * STAGES, "the second turn")
    assert pair.step() == [follow.id]
    for plane, kept in zip(pair.d_planes, before):
        assert np.array_equal(plane[:, held], kept)


@pytest.mark.parametrize("client_left", [False, True])
@pytest.mark.parametrize("wrote", [False, True], ids=["nothing sent", "bytes sent"])
def test_a_transfer_that_ends_early_gives_all_back_once_no_write_can_come(
    pair, wrote, client_left
):
    """Prefill failed, or the client left and the router told both sides. Without a
    byte sent decode has its pages back at once, else after the hold of 60 s, in which
    nobody else gets them."""
    free = pair.sched.block_manager.kv.num_free
    seq = pair.receive("gone", list(range(12)))
    blocks, slot = list(seq.block_table), seq.state_slot
    pair.prefill("gone", list(range(12)), [5, 1, 8], slot=2)
    pair.deliver()
    if wrote:
        pair.computed("gone", 0, 8)
        pair.written(0)
    if client_left:
        assert pair.sched.abort_request(seq.id)
        pair.step()
        # Prefill still writes: neither the pages nor the slot are anybody's.
        assert list(seq.block_table) == blocks
        assert pair.sched._num_parked_remote_kv == 1
    pair.cancelled("gone")
    wait_until(lambda: len(pair.sent) == STAGES, "every stage's report")
    assert {success for _, success in pair.sent} == {False}

    pair.step()
    if wrote:
        assert list(seq.block_table) == blocks
        other = pair.receive("other", list(range(100, 112)))
        assert not set(other.block_table) & set(blocks) and other.state_slot != slot
        pair.clock.skew += 61
        pair.step()
    assert not seq.block_table
    assert seq.leave_reason == ("aborted" if client_left else KV_NOT_ARRIVED)
    assert not pair.sched.deferred_free_blocks
    held = 3 if wrote else 0  # the other request's
    assert pair.sched.block_manager.kv.num_free == free - held
    assert pair.sched._num_parked_remote_kv == (1 if wrote else 0)
    assert pair.sched.block_manager.state.num_free() == SLOTS - (1 if wrote else 0)


def test_a_write_that_lands_after_its_transfer_failed_hits_no_other_request(pair):
    """Mooncake gives up on a write without taking it back."""
    seq = pair.receive("slow", list(range(12)))
    blocks = list(seq.block_table)
    pair.prefill("slow", list(range(12)), [5, 1, 8], slot=2)
    late, engine = [], pair.stages[3].transfer_engine
    engine.batch_transfer_sync_write = lambda *write: late.append(write) or -1
    pair.deliver()
    for stage in range(STAGES):
        pair.computed("slow", stage, 12)
        pair.ended("slow", stage, slot=2)
    wait_until(lambda: len(pair.sent) == STAGES, "every stage's report")
    assert dict(pair.sent)[3] is False and sum(ok for _, ok in pair.sent) == STAGES - 1
    pair.step()
    other = pair.receive("other", list(range(100, 112)))
    pair.d_planes[0][:, list(other.block_table)] = 77
    ((_, sources, destinations, sizes),) = late
    for source, destination, size in zip(sources, destinations, sizes):
        ctypes.memmove(destination, source, size)
    assert (pair.d_planes[0][:, list(other.block_table)] == 77).all()
    assert pair.pages(3, [5, 1, 8], blocks)  # where it was sent, and nowhere else
    pair.clock.skew += 61
    pair.step()
    assert not seq.block_table and seq.leave_reason == KV_NOT_ARRIVED
