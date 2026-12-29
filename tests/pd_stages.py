# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A P/D prefill of eight pipeline stages in front of a decode, on CPU, for the tests of
early handoff over a pipeline.

`PdStages` is `test_mooncake_store_state_removal.Pipeline` (the real scheduler, block
manager and Mooncake Store connector, a pool a stage, everything stepped by hand in a
random order) with the rest of a P/D producer: the real Mooncake P/D connector beside
the Store, on the head and on every stage, and

- a GPU a stage (`Gpu`): what a stage launches runs later, in order, a pass on a stage
  behind the same pass on the stage before. A pass writes what the tokens of its prompt
  say into the KV blocks and the state slot it was given, and checks what it reads there;
- send workers (`Jobs`): the real send functions, one at a time, each until it ends or
  waits for something that has not happened;
- a decode (`Decode`): it asks every stage for a request's KV some time after prefill
  answered, some of the prompt in its own cache, and compares each byte it received.

`last_pass` is ATOM_PD_EARLY_HANDOFF_LAST_PASS, None for unset. `beside`: the Store's loads
go beside the passes and between them, as with ATOM_STORE_LOAD_SIDE_STREAM (an unpack
waits for the passes that use its blocks) and ATOM_PP_HEAD_LOADS_BETWEEN (the head's step
is `LoadsBetween`'s); else behind all launched passes, in the rhythm of the batches.
"""

from __future__ import annotations

import hashlib
import itertools
import pickle
import struct
import threading
from collections import OrderedDict, deque
from functools import partial
from types import SimpleNamespace

import numpy as np
import test_mooncake_store_state_removal as stage_tests
import torch
from aiter_stub import stubbed_aiter
from kv_store_test_support import BLOCK, BYTES_PER_BLOCK

from atom.kv_transfer.disaggregation import chunked_prefill
from atom.kv_transfer.disaggregation.multi import multi_connector as multi_mod
from atom.kv_transfer.offload.hybrid.kimi_k3 import connector as k3_connector
from atom.model_engine.scheduler import ScheduledBatchOutput
from atom.model_engine.sequence import Sequence
from atom.sampling_params import SamplingParams

with stubbed_aiter():
    from atom.kv_transfer.disaggregation.mooncake import mooncake_connector as mc
    from atom.model_engine.pp_engine_core import pipeline_has_room, report_batch
    from atom.model_engine.pp_loads_between import LoadsBetween

STAGES, UNIT = stage_tests.STAGES, stage_tests.UNIT
TOKEN_BYTES = BYTES_PER_BLOCK // BLOCK
STATE_BYTES = 3 * UNIT
JUNK_TOKEN = 99_999  # what a row samples whose prompt goes on: nobody may take it
# Addresses of nothing: a stage's KV blocks and state slots, and the decode's, where
# each stage has a region of its own.
P_KV, P_SLOT, D_KV, D_SLOT, REGION = 1 << 40, 1 << 41, 1 << 50, 1 << 51, 1 << 44


# --- what a prompt leaves in memory --------------------------------------------------


def _chain(tokens):
    """One number for every position of `tokens`, of it and all before it."""
    chain, h = [], 0
    for token in tokens:
        h = (h * 1_000_003 ^ int(token) ^ 0x9E3779B97F4A7C15) & (1 << 64) - 1
        chain.append(h)
    return chain


def kv_of(chain, start, end, rank):
    """The KV of positions `start` to `end` on stage `rank`."""
    return b"".join(
        struct.pack("<I", (h ^ h >> 32) + rank * 0x01000193 & 0xFFFFFFFF)
        for h in chain[start:end]
    )


def state_of(chain, end, rank):
    """The recurrent state after `end` tokens on stage `rank`."""
    h = chain[end - 1]
    return struct.pack("<3Q", h, h ^ rank + 1, end)


def first_token_of(chain):
    return 100_000 + chain[-1] % 50_000


# --- the device ----------------------------------------------------------------------


class Gpu:
    """What a stage launched, in order; it runs when stepped or waited for."""

    def __init__(self, before=None):
        self.before = before  # the stage before, whose pass comes first
        self.work: deque = deque()
        self.launched = self.done = 0
        self.pass_ends: list[int] = []  # by pass: the work it ends with
        self.uses: list[tuple[set, set]] = []  # by pass: its blocks and state slots

    def launch(self, fn, is_pass=False):
        self.work.append((fn, len(self.pass_ends) if is_pass else None))
        self.launched += 1
        if is_pass:
            self.pass_ends.append(self.launched)

    def run_users(self, blocks, slots):
        """The passes that use one of these are done."""
        for end, (used_blocks, used_slots) in zip(self.pass_ends, self.uses):
            if end > self.done and (
                not used_blocks.isdisjoint(blocks) or not used_slots.isdisjoint(slots)
            ):
                self.run(end)

    def step(self):
        fn, number = self.work.popleft()
        if number is not None and self.before is not None:
            self.before.run(self.before.pass_ends[number])
        fn()
        self.done += 1

    def run(self, until=None):
        while self.work and (until is None or self.done < until):
            self.step()

    @property
    def passes_left(self):
        return sum(end > self.done for end in self.pass_ends[-3:])


class Event:
    """`torch.cuda.Event` on the stage that is at work (`PdStages.at`)."""

    stages = None  # the PdStages under test

    def record(self, *_):
        self.gpu = self.stages.gpus[self.stages.now_at]
        self.end = self.gpu.launched

    def synchronize(self):
        self.gpu.run(self.end)

    def query(self):
        return self.gpu.done >= self.end


# --- the send workers ----------------------------------------------------------------


class Job(threading.Thread):
    """A send on a thread of its own that only runs while the simulator waits for it."""

    def __init__(self, fn):
        super().__init__(daemon=True)
        self.fn, self.error, self.ended = fn, None, False
        self.ready = lambda: True
        self._go, self._back = threading.Semaphore(0), threading.Semaphore(0)

    def run(self):
        self._go.acquire()
        try:
            self.fn()
        except BaseException as error:  # noqa: BLE001 - raised by `resume`
            self.error = error
        self.ended = True
        self._back.release()

    def resume(self):
        if not self.is_alive():
            self.start()
        self._go.release()
        self._back.acquire()
        if self.error is not None:
            raise self.error

    def wait(self, ready):
        self.ready = ready
        self._back.release()
        self._go.acquire()


class Jobs:
    """An executor of `workers` send threads: a job that waits holds its thread."""

    def __init__(self, workers):
        self.workers, self.queue, self.running = workers, deque(), []

    def submit(self, fn, *args, **kwargs):
        self.queue.append(Job(partial(fn, *args, **kwargs)))

    def runnable(self):
        self.running = [job for job in self.running if not job.ended]
        while self.queue and len(self.running) < self.workers:
            self.running.append(self.queue.popleft())
        return [job for job in self.running if job.ready()]


def _condition(clock):
    """`threading.Condition` for one thread at a time, by the simulator's clock."""

    class Condition:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def notify_all(self):
            pass

        def wait_for(self, predicate, timeout=None):
            end = clock.now + timeout
            if not predicate():
                threading.current_thread().wait(lambda: predicate() or clock.now >= end)
            return predicate()

    return Condition


# --- the decode ----------------------------------------------------------------------


class Decode:
    """Asks for what prefill answered with, and looks at what came."""

    def __init__(self, stages, rng, *, asks=1.0):
        self.stages, self.rng, self.asks = stages, rng, asks
        # Whether it takes the hand-off from the last stage alone, where P offers it.
        self.from_last_stage = True
        self.memory: dict[int, bytes] = {}  # by address: a block, or a slot
        self.answered: dict[str, float] = {}  # when prefill let its router answer
        self.asked: dict[str, SimpleNamespace] = {}
        self.todo: list = []  # what it will do next, in any order
        self.complete: list[str] = []
        self.failed: list[str] = []
        self._blocks = iter(range(1 << 30))
        self._slots = iter(range(1 << 30))

    def send(self, transfer_id):
        """`EarlyAnswerSender.send`: from here on the router knows."""
        assert transfer_id not in self.answered, "answered twice"
        self.answered[transfer_id] = self.stages.clock.now
        self.stages.on_answer(self.stages.by_transfer[transfer_id])
        if self.rng.random() < self.asks:
            self.todo.append(partial(self._admit, transfer_id))

    def _admit(self, transfer_id):
        """Reserve the prompt's blocks and a slot, and ask every stage."""
        seq = self.stages.by_transfer[transfer_id]
        blocks = -(-seq.num_prompt_tokens // BLOCK)
        held = self.rng.randrange(blocks) if self.rng.random() < 0.5 else 0
        ids = [next(self._blocks) for _ in range(blocks - held)]
        self.rng.shuffle(ids)
        slot = next(self._slots)
        self.asked[transfer_id] = SimpleNamespace(
            seq=seq, held=held, ids=ids, slot=slot, reports={}
        )
        request = {
            "chunked_transfer": True,
            "request_id": f"d-{transfer_id}",
            "transfer_id": transfer_id,
            "prompt_digest": digest(seq),
            "consumer_host": "decode",
            "consumer_rpc_port": 1,
            "notify_host": "decode",
            "notify_port": 2,
            "write_nonce": 3,
            "consumer_tp_size": 1,
            "consumer_tp_rank": 0,
            "num_computed_blocks": held,
            "dst_block_ids": ids,
            "has_slot_regions": True,
            "dst_slot_index": slot,
            "dst_swa_block_ids": [slot],
            "consumer_region_roles": [None] * STAGES,
            "consumer_block_bpb": [BYTES_PER_BLOCK] * STAGES,
            "consumer_block_base_addrs": [D_KV + REGION * r for r in range(STAGES)],
            "consumer_slot_base_addrs": [D_SLOT + REGION * r for r in range(STAGES)],
            "consumer_slot_bps": [STATE_BYTES] * STAGES,
        }
        if self.stages.last_pass is not None and self.from_last_stage:
            request["handoff_from_last_stage"] = True  # as the answer says
        for rank in range(STAGES):
            self.todo.append(partial(self.stages.write_request, rank, dict(request)))

    def report(self, rank, data, *, success, started_writes=None):
        """A stage's write-done (`_notify_transfer_result`)."""
        transfer = data["transfer_id"]
        asked = self.asked[transfer]
        assert rank not in asked.reports, "a stage reported twice"
        asked.reports[rank] = (success, started_writes, data.get("prefill_handoff"))
        if len(asked.reports) < STAGES:
            return
        # Not here, inside the send worker, which would take a failed check for a
        # failed transfer.
        self.todo.append(partial(self._end, transfer))

    def _end(self, transfer):
        reports = self.asked[transfer].reports.values()
        if not all(ok for ok, _, _ in reports):
            self.failed.append(transfer)
            return
        reports = self.asked[transfer].reports
        handoffs = {rank: handoff for rank, (_, _, handoff) in reports.items()}
        last = handoffs[STAGES - 1]
        seq = self.asked[transfer].seq
        assert last["first_token_id"] == first_token_of(self.stages.tokens[seq.id])
        assert last["draft_token_ids"] == []
        assert last["prefix_cache_hit_tokens"] == seq.prefix_cache_hit_tokens
        alone = self.stages.last_pass is not None and self.from_last_stage
        assert all(
            handoff == (None if alone and rank < STAGES - 1 else last)
            for rank, handoff in handoffs.items()
        )
        self._compare(self.asked[transfer])
        self.complete.append(transfer)

    def _compare(self, asked):
        """Every byte a request needs beyond what the decode held is the prompt's."""
        tokens = list(asked.seq.prompt_token_ids)
        chain = _chain(tokens)
        for rank in range(STAGES):
            for i, block in enumerate(asked.ids, start=asked.held):
                start, end = i * BLOCK, min((i + 1) * BLOCK, len(tokens))
                want = kv_of(chain, start, end, rank)
                got = self.memory.get(D_KV + REGION * rank + block * BYTES_PER_BLOCK)
                assert (
                    got is not None and got[: len(want)] == want
                ), f"stage {rank}: block {i} of {asked.seq.id} holds something else"
            got = self.memory.get(D_SLOT + REGION * rank + asked.slot * STATE_BYTES)
            assert got == state_of(
                chain, len(tokens), rank
            ), f"stage {rank}: the state of {asked.seq.id} is not the prompt's"


def digest(seq):
    tokens = np.asarray(seq.prompt_token_ids, dtype="<i4").tobytes()
    return hashlib.sha256(tokens).hexdigest()


class Nic:
    """Copies between the made-up addresses of a stage and of the decode."""

    def __init__(self, stages, rank):
        self.stages, self.rank, self.writes = stages, rank, []

    def batch_transfer_sync_write(self, target, sources, destinations, sizes):
        memory = self.stages.decode.memory
        for src, dst, size in zip(sources, destinations, sizes, strict=True):
            if src >= P_SLOT:
                slot, rest = divmod(src - P_SLOT, STATE_BYTES)
                assert not rest and size == STATE_BYTES
                memory[dst] = self.stages.slot(self.rank, slot)
                self.writes.append(("state", slot))
                continue
            block, rest = divmod(src - P_KV, BYTES_PER_BLOCK)
            assert not rest and not size % BYTES_PER_BLOCK
            for i in range(size // BYTES_PER_BLOCK):
                memory[dst + i * BYTES_PER_BLOCK] = self.stages.kv(self.rank, block + i)
            self.writes.append(("kv", block))
        return 0


# --- the prefill ---------------------------------------------------------------------


class PdStages(stage_tests.Pipeline):
    """The Store's eight stages as a P/D producer; see the module's docstring.

    `send_workers`: the producer's `num_worker_threads`. `asks`: the share of the answered
    requests whose decode ever asks.
    """

    def __init__(
        self,
        monkeypatch,
        cluster,
        seed,
        *,
        blocks,
        stall=0.0,
        last_pass=None,
        beside=True,
        send_workers=4,
        asks=1.0,
    ):
        self.monkeypatch, self.num_blocks = monkeypatch, blocks
        self.last_pass, self.beside = last_pass, beside
        if last_pass is None:
            monkeypatch.delenv("ATOM_PD_EARLY_HANDOFF_LAST_PASS", raising=False)
        else:
            monkeypatch.setenv("ATOM_PD_EARLY_HANDOFF_LAST_PASS", str(last_pass))
        self.now_at = 0
        monkeypatch.setattr(mc, "get_ip", lambda: "127.0.0.1")
        monkeypatch.setattr(mc, "get_open_port", lambda: 6400)
        monkeypatch.setattr(
            chunked_prefill,
            "threading",
            SimpleNamespace(Condition=_condition(cluster.clock)),
        )
        super().__init__(monkeypatch, cluster, seed, blocks=blocks, stall=stall)
        self.gpus: list[Gpu] = []
        for _ in range(STAGES):
            self.gpus.append(Gpu(self.gpus[-1] if self.gpus else None))
        Event.stages = self
        monkeypatch.setattr(torch.cuda, "Event", Event)
        monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: None)
        # A save, a state store and a state load behind what the stage has launched.
        monkeypatch.setattr(k3_connector, "record_save_fence", self._fence)
        monkeypatch.setattr(
            "atom.kv_transfer.offload.dense.connector.record_save_fence", self._fence
        )
        self.decode = self.pd._early_answer = Decode(self, self.rng, asks=asks)
        self.by_transfer: dict[str, Sequence] = {}
        self.send_workers = send_workers
        self.jobs: list[list[Jobs]] = []  # by stage
        self.senders = [self._sender(rank) for rank in range(STAGES)]
        for rank in range(STAGES):
            self._behind_the_passes(rank)
            worker = multi_mod.MultiConnector.__new__(multi_mod.MultiConnector)
            worker._connectors = [self.senders[rank], self.workers[rank]]
            self.workers[rank] = worker
        self.head.runner_mgr.call_func_with_aggregation = lambda _: self._finished(0)
        self.head.pp_transport.send_metadata = self._send_metadata
        self.head._ingested_seqs = 0
        if beside:
            self.head._pp_head_step = LoadsBetween(self.head, pipeline_has_room).step
        self.launched = [0] * STAGES
        # By stage: the requests whose last pass it has launched.
        self.ended_on: list[set[int]] = [set() for _ in range(STAGES)]
        # Whether a stage has taken the metadata of the batch it launches next.
        self.opened = [False] * STAGES
        self.tokens: dict[int, list[int]] = {}
        self.passes_checked = 0
        # What the last stage's engine has to report: a batch and its sampled tokens.
        self.sampled: deque = deque()
        last = self.senders[-1]
        self.last_engine = SimpleNamespace(
            _ends_transfers=last_pass is not None,
            runner_mgr=SimpleNamespace(
                call_func=lambda name, *a: getattr(last, name)(*a)
            ),
            pp_transport=SimpleNamespace(
                send_completion=lambda ids, out=None: self.outputs.append(
                    (list(ids), out)
                )
            ),
        )
        self.in_front: list[int] = []  # of each answer: the passes before its last one

    # The Store's scheduler half, with the P/D connector in front of it: what the
    # base class builds is what the scheduler gets.
    @property
    def offload(self):
        return self._composite

    @offload.setter
    def offload(self, store):
        config = self._config()
        config.kv_transfer_config = {"kv_role": "kv_producer", "handshake_port": 6301}
        config.num_kvcache_blocks = self.num_blocks
        config.pipeline_parallel_size = STAGES
        config.kv_cache_block_size = BLOCK
        config.decode_context_parallel_size = 1
        config.tensor_parallel_size = 1
        config.parallel_config = SimpleNamespace(
            data_parallel_size=1, data_parallel_rank=0
        )
        self.store = store
        self.pd = mc.MooncakeConnectorScheduler(config)
        self.monkeypatch.setattr(
            multi_mod, "_build_subconnectors", lambda config, role: [self.pd, store]
        )
        self._composite = multi_mod.MultiConnectorScheduler(config)
        self._composite._namespace = store._namespace

    # -- a stage's P/D worker
    def _sender(self, rank):
        c = mc.MooncakeConnector.__new__(mc.MooncakeConnector)
        vars(c).update(
            is_producer=True,
            tp_size=1,
            tp_rank=0,
            dp_rank=0,
            dcp_size=1,
            pp_size=STAGES,
            pp_rank=rank,
            block_size=BLOCK,
            _num_local_layers=1,
            _start_layer=rank,
            _block_regions=[(P_KV, BYTES_PER_BLOCK)],
            _per_block_bytes_list=[BYTES_PER_BLOCK],
            _block_region_roles=[None],
            _block_region_consumer_indices=[rank],
            _block_head_major_runs=(None,),
            _block_unit_specs=None,
            _unit_layout=None,
            _slot_regions=[(P_SLOT, STATE_BYTES)],
            _slot_region_consumer_indices=[rank],
            _slot_region_tp_segments=None,
            _slot_region_tp_replicated=None,
            _swa_block_regions=[],
            _has_draft_ring=False,
            _fp4_index_layout=False,
            _gather_slot=None,
            _kv_staging=None,
            _kv_staging_reserve=0,
            _landing_spec=None,
            _index_staging_pool_size=0,
            _completed_prefills_lock=threading.Lock(),
            _chunked_prefills={},
            _chunked_local_ids={},
            _chunked_admissions={},
            _admission_results=set(),
            _retired_chunked_transfers=OrderedDict(),
            _pending_chunked_requests=[],
            _kv_cache_ready_events={},
            _kv_cache_ready_batches=deque(),
            _kv_ready_expired={},
            _kv_ready_done_event=None,
            _received_handoffs={},
            _completion_lock=threading.Lock(),
            _pending_recv_acks={},
            _pending_recv_stall_watch={},
            _held_failures={},
            done_sending=set(),
            done_recving=set(),
            failed_recving=set(),
            _rail_pool=None,
            _cuda_device=0,
            transfer_engine=Nic(self, rank),
            _num_send_workers=self.send_workers,
        )
        c._completed_prefills_cv = threading.Condition(c._completed_prefills_lock)
        c._send_executor = Jobs(self.send_workers)
        self.jobs.append([c._send_executor])
        if self.last_pass is not None:  # as `MooncakeConnector.__init__`
            c._handover_executor = Jobs(mc.HANDOVER_THREADS)
            c._write_slots = threading.BoundedSemaphore(self.send_workers)
            self.jobs[rank].append(c._handover_executor)
        real = c._notify_transfer_result

        def notify(data, *, success, started_writes=None):
            sent = []
            c._send_write_done = lambda *a, **kw: sent.append(kw)
            real(data, success=success, started_writes=started_writes)
            [kw] = sent
            self.decode.report(
                rank, data, success=success, started_writes=kw["started_writes"]
            )

        c._notify_transfer_result = notify
        return c

    def _behind_the_passes(self, rank):
        """The Store's unpacks into a stage's blocks and slots run behind the passes it
        has launched (`beside`: those that use them), its packs behind their fence."""
        worker, gpu = self.workers[rank], self.gpus[rank]
        kv, unpack = worker._gpu_connector, worker._gpu_connector.batched_to_gpu
        pack, codec = kv.batched_from_gpu, worker._state_tier.codec

        def to_gpu(slots, starts, ends, *, block_ids):
            if self.beside:
                into = [
                    block_ids[s // BLOCK : e // BLOCK] for s, e in zip(starts, ends)
                ]
                gpu.run_users(set(itertools.chain.from_iterable(into)), ())
            else:
                gpu.run()
            return unpack(slots, starts, ends, block_ids=block_ids)

        def from_gpu(*args, producer_event=None, **kwargs):
            if producer_event is not None:
                producer_event.synchronize()
            return pack(*args, producer_event=producer_event, **kwargs)

        kv.batched_to_gpu, kv.batched_from_gpu = to_gpu, from_gpu
        get = codec.get

        def get_behind(h, slot, *args, **kwargs):
            gpu.run_users((), {slot})  # as today, with or without the switches
            return get(h, slot, *args, **kwargs)

        codec.get = get_behind

    def _fence(self):
        event = Event()
        event.record()
        return event

    def kv(self, rank, block):
        store = self.workers[rank]._connectors[1]._gpu_connector
        return store.kv.get(block, store.pattern(block))

    def slot(self, rank, slot):
        return self._backend(rank).slots[slot].numpy().tobytes()

    def _backend(self, rank):
        return self.backends[rank]

    def _worker(self, rank, blocks, slots):
        worker = super()._worker(rank, blocks, slots)
        if not hasattr(self, "backends"):
            self.backends = []
        self.backends.append(worker._state_tier.codec._backend)
        return worker

    # -- a pass
    def _launch(self, rank, batch):
        """What the runner's forward does with `batch` on stage `rank`."""
        tables = [list(table) for table in batch.block_tables]
        slots = dict(zip(batch.state_rows, batch.state_slots_committed))
        rows = [
            (i, tables[k], slots[k], int(batch.num_cached_tokens[k]), int(end))
            for k, (i, end) in enumerate(zip(batch.req_ids, batch.context_lens))
        ]
        self.gpus[rank].launch(partial(self._compute, rank, batch, rows), is_pass=True)
        self.gpus[rank].uses.append(
            (set(batch.used_kv_blocks().tolist()), set(batch.used_state_slots()))
        )
        self.launched[rank] += 1
        self.ended_on[rank].update(
            i for i, final in zip(batch.req_ids, batch.is_final_chunk) if final
        )
        self.workers[rank].publish_prefill_chunks(batch)

    def _compute(self, rank, batch, rows):
        """On the GPU: the state copies, then each prompt's piece."""
        backend, ops = self._backend(rank), batch.state_maintenance_ops
        assert not ops.relocations and not ops.block_copies
        for op in ops.checkpoint_stores:
            for unit, row in zip(op.unit_ids, backend.slots[op.src_slot]):
                backend.units[unit] = row
        for op in ops.checkpoint_restores:
            for unit, row in zip(op.unit_ids, backend.slots[op.dst_slot]):
                row.copy_(backend.units[unit])
        kv = self.workers[rank]._connectors[1]._gpu_connector.kv
        for i, table, slot, start, end in rows:
            chain = self.tokens[i]
            for k in range(-(-start // BLOCK)):
                stop = min((k + 1) * BLOCK, start)
                want = kv_of(chain, k * BLOCK, stop, rank)
                assert self.kv(rank, table[k])[: len(want)] == want, "KV of a hit"
            if start:
                assert self.slot(rank, slot) == state_of(chain, start, rank), "state"
            for k in range(start // BLOCK, -(-end // BLOCK)):
                first, stop = max(start, k * BLOCK), min(end, (k + 1) * BLOCK)
                block = bytearray(self.kv(rank, table[k]))
                at = (first - k * BLOCK) * TOKEN_BYTES
                new = kv_of(chain, first, stop, rank)
                block[at : at + len(new)] = new
                kv[table[k]] = bytes(block)
            new = torch.frombuffer(
                bytearray(state_of(chain, end, rank)), dtype=torch.uint8
            )
            backend.slots[slot] = new.reshape(3, UNIT)
            self.passes_checked += 1
        if rank == STAGES - 1:
            ids, output = list(batch.req_ids), None
            if batch.produces_output():
                tokens = [
                    (first_token_of(self.tokens[i]) if final else JUNK_TOKEN,)
                    for i, final in zip(ids, batch.is_final_chunk)
                ]
                output = ScheduledBatchOutput(ids, tokens, None, None, None)
            self.sampled.append((batch, output))

    # -- the stages' engines
    def _send_metadata(self, batch):
        payload = pickle.dumps(batch)
        for rank in range(1, STAGES):
            self.sent[rank].append(pickle.loads(payload))

    def _call_first_stage(self, name, *args, **_):
        if name == "forward_would_wait":
            return self.gpus[0].passes_left > 1
        if name == "process_kvconnector_output":
            self._start(0, pickle.loads(pickle.dumps(args[0])))
        elif name == "forward":
            # Inside the call: the launch lead, and what other threads do meanwhile.
            while self.gpus[0].passes_left > 1:
                self.gpus[0].step()
            for job in self.jobs_of(0):
                job.resume()
            self.now_at = 0
            self._launch(0, pickle.loads(pickle.dumps(args[0])))
        return None

    def _start(self, rank, meta):
        self.now_at = rank
        self.workers[rank].start_load_kv(meta)

    def _finished(self, rank):
        self.now_at = rank
        return self.workers[rank].get_finished()

    def _later_stage(self, rank):
        """A turn of `_downstream_busy_loop`: the next batch's metadata, or its launch
        once the stage before has launched it and the launch lead allows, and a poll."""
        sent = self.sent[rank]
        if sent and not self.opened[rank]:
            self.opened[rank] = True
            if sent[0].connector_meta_output is not None:
                self._start(rank, sent[0].connector_meta_output)
            if not sent[0].req_ids:
                sent.popleft()
                self.opened[rank] = False
        elif (
            sent
            and self.launched[rank - 1] > self.launched[rank]
            and self.gpus[rank].passes_left <= 1
        ):
            self.now_at = rank
            self._launch(rank, sent.popleft())
            self.opened[rank] = False
        self.status.append((rank, self._finished(rank)))

    def write_request(self, rank, request):
        """The decode's write request reaches stage `rank`'s listener."""
        sender = self.senders[rank]
        with sender._completed_prefills_lock:
            sender._pending_chunked_requests.append((request, self.clock.now))
        self.now_at = rank
        sender._dispatch_ready_chunked_requests()

    # -- the requests
    def add(self, tokens):
        transfer = f"early-{len(self.by_transfer)}"
        seq = Sequence(
            list(tokens),
            BLOCK,
            sampling_params=SamplingParams(max_tokens=1),
            has_per_req_cache=True,
            kv_transfer_params={
                "chunked_transfer": True,
                "do_remote_decode": True,
                "do_remote_prefill": False,
                "transfer_id": transfer,
                "pd_early_handoff": True,
            },
        )
        self.by_transfer[transfer], self.tokens[seq.id] = seq, _chain(tokens)
        self.head._ingested_seqs += 1
        self.scheduler.add(seq)
        self.offload.offer_lookups([seq])
        return seq

    def jobs_of(self, rank):
        """The sends of stage `rank` that wait for nothing."""
        return [job for jobs in self.jobs[rank] for job in jobs.runnable()]

    def step(self):
        rng = self.rng
        kind = rng.random()
        if kind < 0.1:
            busy = [gpu for gpu in self.gpus if gpu.work and self._may_run(gpu)]
            if busy:
                return rng.choice(busy).step()
        elif kind < 0.25:
            jobs = [job for rank in range(STAGES) for job in self.jobs_of(rank)]
            if jobs:
                return rng.choice(jobs).resume()
        elif kind < 0.35 and self.decode.todo:
            return self.decode.todo.pop(rng.randrange(len(self.decode.todo)))()
        elif kind < 0.4 and self.sampled:
            return report_batch(self.last_engine, *self.sampled.popleft())
        return super().step()

    def on_answer(self, seq):
        """An answer leaves: with the setting, not before the pass that ends the prompt
        is scheduled, and with no more passes in front of it than it says."""
        if self.last_pass is None:
            return
        assert str(seq.id) in self.pd._awaiting_send, "answered, its blocks not claimed"
        before = 0
        for batch, _, _ in self.head._in_flight:
            ends = dict(zip(batch.req_ids, batch.is_final_chunk or ()))
            if ends.get(seq.id):
                break
            before += 1  # all of them, if the last pass is being put together now
        assert before <= self.last_pass
        self.in_front.append(before)

    @staticmethod
    def _may_run(gpu):
        number = gpu.work[0][1]
        return (
            number is None
            or gpu.before is None
            or len(gpu.before.pass_ends) > number
            and gpu.before.done >= gpu.before.pass_ends[number]
        )

    def busy(self):
        for rank in range(STAGES):
            self.jobs_of(rank)  # the ended ones leave their threads
        return bool(
            super().busy()
            or any(gpu.work for gpu in self.gpus)
            or self.sampled
            or self.decode.todo
            or any(jobs.queue or jobs.running for own in self.jobs for jobs in own)
        )

    # -- by hand
    def fill(self):
        """The head launches while the pipeline has room, and no stage follows; the
        decode asks for what is answered."""
        idle = 0
        while pipeline_has_room(self.head) and idle < 5:
            for thread in self.threads:
                while thread.tasks:
                    thread.step()
            self.gpus[0].run()
            before = self.launched[0]
            self.clock.now += 0.01
            self.head._pp_head_step()
            idle = 0 if self.launched[0] > before else idle + 1
        self.send()

    def send(self):
        """Every send goes as far as it can, and the decode takes note of it."""
        while self.decode.todo or any(map(self.jobs_of, range(STAGES))):
            while self.decode.todo:
                self.decode.todo.pop(0)()
            for rank in range(STAGES):
                for job in self.jobs_of(rank):
                    job.resume()

    def run_through(self, seq):
        """The pass that ends `seq`'s prompt goes through all stages, and those before
        it; what the head has sent behind it stays queued on them."""
        for rank in range(1, STAGES):
            while seq.id not in self.ended_on[rank]:
                self.gpus[rank].run()
                self._later_stage(rank)
                self.send()
        self.gpus[-1].run()
        while self.sampled:
            report_batch(self.last_engine, *self.sampled.popleft())
        self.send()

    # -- at the end
    def assert_nothing_left(self):
        """No request, claim, pin, seat, state slot or block of one is left."""
        sched, bm, pd = self.scheduler, self.bm, self.pd
        assert not sched.waiting and not sched.running
        assert not sched.deferred_free_blocks and not sched._num_parked_remote_kv
        kept = (
            "_awaiting_send _early_sources _pending_early_answers _spec_pins "
            "_spec_state_pins _answered _chunked_waiting _reqs_need_save "
            "_pending_chunked_admissions _producer_admission_undo _source_tables "
            "_answers_due"
        )
        left = {name: getattr(pd, name) for name in kept.split() if getattr(pd, name)}
        assert not left, left
        assert not pd._pinned_pages
        for rank, sender in enumerate(self.senders):
            kept = (
                "_chunked_prefills _chunked_local_ids _chunked_admissions "
                "_pending_chunked_requests"
            )
            left = {name: getattr(sender, name) for name in kept.split()}
            assert not any(left.values()), (rank, left)
        # A request aborted while its state load was parked leaves its slot aside until
        # the reclaim of lost reports, with or without a P/D connector.
        aside = sum(map(len, bm._orphan_load_slots.values()))
        assert bm.state.num_free() + aside == bm.state.num_slots
        images = bm.paged_state_checkpoints.store
        assert bm.kv.num_used == len(images.records) * images.units_per_checkpoint
