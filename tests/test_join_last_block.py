# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_PREFILL_JOIN_LAST_BLOCK: a prompt's last block in the forward before it.

A DSpark draft window is one ring a request. Its checkpoint sits on the prompt's
last block boundary, what the decode instance takes is the ring at the prompt's
end, so a forward stopped at the boundary and the last tokens ran in one of
their own. The ring holds a block more than a resume reads: a forward that runs
to the end leaves both, and the image is copied behind it.

The real scheduler, block manager and UMBP pool (over the model of its service),
MoRI-IO's scheduler half, `ModelRunner.forward`, `CommonAttentionBuilder.build`
and `DraftWindowStateBuilder`, CPU only, at M3.1's geometry (128-token blocks, a
4096-token window, 33 ring blocks). The device is one stream that runs late: what
a step reads and writes happens when the stream gets there. A context row's bytes
are a hash of the prompt up to it. Checked, over random conversations:
  * every image, where its units are read, holds the window behind its boundary,
    and every ring sent, where it is read, the window behind the prompt's end:
    the bytes the two-forward path leaves there, and the only rows that differ
    are ones the draft's own window read (`_window_rows`) does not reach;
  * no pass exceeds the budget, every prompt token past the hit is computed once
    and in order, and one prompt at a time gets the same hits in fewer passes;
  * where a forward may not run on, the last block keeps its own;
  * off, or where it does not apply, nothing is asked or sent.
"""

# Pytest discovers the imported fixtures by their original names.
# ruff: noqa: F811

from __future__ import annotations

import ctypes
import pickle
import random
import time
import types
from itertools import accumulate

import numpy as np
import pytest
import torch
from aiter_stub import atom_under_stubs, atom_without_aiter
from conftest import MockConfig
from test_draft_window_state import _Binding, _runner
from test_draft_window_umbp import umbp_pools  # noqa: F401

import atom.spec_decode.draft_window_state as dws
import atom.utils.forward_context as fc
from atom.kv_transfer.disaggregation.types import KVConnectorOutput, KVTransferRegion
from atom.model_engine.block_manager import BlockManager
from atom.model_engine.first_tokens import TOKEN_LATER
from atom.model_engine.kv_block import STATE_SLOT_CLASS
from atom.model_engine.page_unit_checkpoint import (
    STORES_BEHIND_DESCRIPTORS,
    CheckpointStoreOp,
    PagedStateCheckpointSpec,
)
from atom.model_engine.per_request_state import StateRebuild
from atom.model_engine.prefix_hash import chained_block_hashes
from atom.model_engine.scheduler import ScheduledBatch, ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence
from atom.model_engine.state_runtime import (
    StateMaintenanceOps,
    StateRuntime,
    StateTransfer,
)
from atom.model_ops.attentions.mha_kv_pool import MhaKvPool
from atom.model_ops.attentions.token_layout.batch_ids import build_query_layout
from atom.model_ops.attentions.token_layout.prefill import prefill_positions
from atom.sampling_params import SamplingParams
from atom.spec_decode.draft_kv import DRAFT_KV_ROWS
from atom.spec_decode.draft_window import DraftWindow

BLOCK, WINDOW = 128, 4096
M31 = DraftWindow(window=WINDOW, read_page=16, lookahead=14, block_size=BLOCK)
RING = M31.ring_tokens
REBUILD = StateRebuild(RING, WINDOW)
ON = "ATOM_PREFILL_JOIN_LAST_BLOCK"


@pytest.fixture(scope="module")
def rm():
    with atom_without_aiter() as load:
        backends = load("atom.model_ops.attentions.backends")
        rm = load("atom.model_engine.model_runner")
        rm.build_metadata = backends.CommonAttentionBuilder.build
        rm.window_rows = load("atom.models.minimax_m3.dspark")._window_rows
        yield rm


@pytest.fixture(scope="module")
def moriio():
    with atom_under_stubs() as load:
        return load("atom.kv_transfer.disaggregation.moriio.moriio_connector")


@pytest.fixture(autouse=True)
def p_env(monkeypatch):
    """The scheduling options of the DEP2 prefill instance."""
    for name, value in {
        "ATOM_DSPARK_PD_IMMEDIATE_OUTPUT": "1",
        "ATOM_HOST_IP": "10.0.0.1",
        "ATOM_PREFILL_ORDER": "cached_first",
        "ATOM_PREFILL_SHORT_LANE": "0.5",
    }.items():
        monkeypatch.setenv(name, value)


# ---- the device --------------------------------------------------------------


class Stream:
    """One device stream. What is queued runs when somebody waits for it."""

    def __init__(self):
        self.queue, self.done, self.issued = [], 0, 0

    def put(self, run):
        self.queue.append(run)
        self.issued += 1
        return self.issued

    def run_to(self, mark):
        while self.done < mark:
            self.queue.pop(0)()
            self.done += 1


class Staging:
    """`DescriptorStaging`: an upload reads its host rows when the stream gets
    there, and a buffer is waited for before it is written again."""

    def __init__(self, stream, rows):
        self.stream, self.num_rows, self.slots, self.waits = stream, rows, {}, []

    def _slot(self, slot):
        if slot not in self.slots:
            host = torch.zeros(self.num_rows, 3, dtype=torch.int64)
            self.slots[slot] = [host, torch.zeros_like(host), 0]
        return self.slots[slot]

    def reserve(self, slots):
        for slot in slots:
            self._slot(slot)

    def rows(self, slot=0):
        host, _, mark = self._slot(slot)
        if mark > self.stream.done:
            self.waits.append(slot)
            self.stream.run_to(mark)
        return host.numpy()

    def upload(self, slot, count):
        host, device, _ = entry = self._slot(slot)

        def run():
            device.numpy()[:count] = host.numpy()[:count]

        entry[2] = self.stream.put(run)
        return device[:count]


def prefix_values(tokens) -> np.ndarray:
    """A value a position, of the tokens up to it and nothing else."""
    mask = (1 << 63) - 1
    return np.fromiter(
        accumulate(tokens, lambda h, t: (h * 6364136223846793005 + t + 1) & mask,
                   initial=1),
        dtype=np.int64, count=len(tokens) + 1,
    )[1:]  # fmt: skip


class Worker:
    """P's runner: the real `forward`, `build` and ring builder on a `Stream`."""

    def __init__(self, rm, monkeypatch, *, slots, blocks, budget, watch):
        self.stream = Stream()
        self.watch = watch
        self.calls = []
        base = _runner(max_bs=slots, cols=RING, tokens=budget)
        base.block_size = BLOCK
        self.vars = base.forward_vars
        builder = self.builder = dws.DraftWindowStateBuilder(base, lambda **_: 0, M31)
        builder._kv_pool = MhaKvPool(
            layers=1, block_size=BLOCK, num_kv_heads=1, head_dim=16,
            kv_dtype=torch.bfloat16,
        )  # fmt: skip
        builder._pool_rows = {DRAFT_KV_ROWS: {_Binding(0, M31.read_page): 0}}
        builder.declare_step_buffers(self.vars)
        builder.allocate_per_req_cache({STATE_SLOT_CLASS: slots})
        rng = np.random.default_rng(0)
        for t in builder._region_tensors():  # an earlier tenant's rows
            raw = t.reshape(-1).view(torch.uint8).numpy()
            raw[:] = rng.integers(0, 255, raw.size, dtype=np.uint8)
        image = builder.checkpoint_image_bytes()
        half = -(-image // 9 // 64) * 64  # an image takes 5 units, the last partly
        self.spec = PagedStateCheckpointSpec(
            2 * half, image, builder.state_transfer().paged_layout_id, image_bytes=image
        )
        base.state_runtime = types.SimpleNamespace(checkpoint_spec=self.spec)
        self.units = [torch.zeros(blocks * half, dtype=torch.uint8) for _ in range(2)]
        builder._target_regions_cache = [
            KVTransferRegion(u.data_ptr(), blocks * half, half) for u in self.units
        ]
        builder._staging = self.staging = Staging(
            self.stream, 2 * slots * builder._copy_plan().num_spans
        )

        def launch(descriptor, plan):
            def run():
                for src, dst, n in descriptor.tolist():
                    ctypes.memmove(dst, src, n)

            self.stream.put(run)

        monkeypatch.setattr(dws, "launch_copy_descriptor", launch)
        monkeypatch.setattr(rm, "launch_copy_descriptor", launch, raising=False)
        self.metadata = types.SimpleNamespace(
            state_owner=builder,
            model_runner=base,
            prepare_prefill=self.prepare_prefill,
        )
        self.build = rm.build_metadata
        self.runner = self.make_runner(rm, monkeypatch)

    def make_runner(self, rm, monkeypatch):
        one = types.SimpleNamespace(world_size=1)
        ctx = types.SimpleNamespace(
            spec_decode_metadata=None,
            context=types.SimpleNamespace(positions=None),
        )
        for name, value in {
            "get_forward_context": lambda: ctx,
            "reset_forward_context": lambda: None,
            "prepare_token_constraints": lambda *a: None,
            "get_pp_group": lambda: one,
            "mark_dp_sync_point": lambda: None,
            "get_kvconnector": lambda *a, **k: None,
        }.items():
            monkeypatch.setattr(rm, name, value)
        r = object.__new__(rm.ModelRunner)
        r.device, r.profiler = "cpu", None
        r.drafter = types.SimpleNamespace(
            draft_kv_duplicates_propose=False,
            context_kv_only=True,
            compute_draft_kv=self.write_context,
        )
        r.tokenID_processor = types.SimpleNamespace(is_pipeline_parallel=False)
        r._advance_forward_vars = r._gate_staging_reuse = lambda: None
        r._mark_staging_h2d_enqueued = r._record_forward_vars_event = lambda: None
        r._settle_target_pcp_split = r._finish_pp_aux = lambda: None
        r._dp_draft_lockstep_active = lambda: False
        r._kv_after_forward = lambda: None
        r._kv_pool_memory = lambda: types.SimpleNamespace(writes_issued=self.fence)
        r.attn_metadata_builder = types.SimpleNamespace(state_owner=self.builder)
        r.prepare_model = self.prepare_model
        r.run_model = lambda input_ids, batch: self.calls.append("model")
        r.run_lm_head = lambda *a: None
        r.postprocess = lambda batch, *a, **k: ScheduledBatchOutput(
            list(batch.req_ids),
            [(TOKEN_LATER,)] * len(batch.req_ids),
            None, None, None,
        )  # fmt: skip
        return r

    def prepare_model(self, batch):
        self.batch, self.calls = batch, []
        tokens = int(batch.total_tokens_num)
        running = min(-(-tokens // 256) * 256, len(self.vars["positions"].np))
        self.build(
            self.metadata, batch, len(batch.req_ids), running, 0, is_prefill=True
        )
        self.watch.restored(self, batch)
        self.running = running
        return None, None, None, None, True, False

    def prepare_prefill(self, batch, running_bs, running_tokens, *_):
        var = self.vars
        lengths = np.asarray(batch.num_scheduled_tokens, dtype=np.int32)
        build_query_layout(
            lengths, running_bs, running_tokens,
            cu_seqlens_q=var["cu_seqlens_q"].np,
            batch_ids=var["batch_id_per_q_token"].np,
        )  # fmt: skip
        prefill_positions(
            np.arange(lengths.sum()), np.asarray(batch.num_cached_tokens),
            var["cu_seqlens_q"].np[: len(lengths) + 1], lengths,
            out=var["positions"].np[: lengths.sum()],
        )  # fmt: skip
        return (types.SimpleNamespace(batch_id_per_q_token=0), None)

    def write_context(self, *_):
        """The context rows' K/V, at the slots the builder staged."""
        self.calls.append("context")
        slots = self.vars["draft_ring_slots"].gpu[: self.running].numpy().copy()
        rows, batch = [], self.batch
        for r, start, n in zip(
            batch.req_ids, batch.num_cached_tokens, batch.num_scheduled_tokens
        ):
            rows.append(self.watch.values[r][int(start) : int(start) + int(n)])
        rows = np.concatenate(rows)
        assert (slots[len(rows) :] == -1).all()
        kept = slots[: len(rows)] >= 0
        at, rows = slots[: len(rows)][kept], rows[kept]
        assert len(np.unique(at)) == len(at)

        def run():
            for r, ring in enumerate(self.rows()):
                ring[at] = (rows ^ r)[:, None]

        self.stream.put(run)

    def fence(self):
        """`writes_issued`: what other readers of the pool wait for."""
        self.calls.append("fence")
        batch = self.batch
        self.ready = self.stream.put(lambda: self.watch.stored(self, batch))

    def rows(self):
        """Each region as `(ring slots, int64)`, the null entry's first."""
        return [
            t.reshape(-1).view(torch.uint8).numpy().view(np.int64)
            .reshape(t.shape[0] * BLOCK, -1)
            for t in self.builder._region_tensors()
        ]  # fmt: skip

    def ring(self, slot):
        """A slot's ring, `(regions, ring_tokens)`: the value each row holds."""
        first = M31.first_entry(slot) * BLOCK
        return self._values([r[first : first + RING] for r in self.rows()])

    def image(self, unit_ids):
        """An image's ring out of its units, as `ring`."""
        ptrs, sizes = self.builder.page_unit_segments(list(unit_ids))
        raw = b"".join(
            ctypes.string_at(p, n) for p, n in zip(ptrs.tolist(), sizes.tolist())
        )
        parts = np.split(np.frombuffer(raw, np.int64), len(self.rows()))
        return self._values([p.reshape(RING, -1) for p in parts])

    @staticmethod
    def _values(regions):
        """A torn row reads as -1."""
        return np.stack(
            [
                np.where((r == r[:, :1]).all(axis=1), r[:, 0] ^ i, -1)
                for i, r in enumerate(regions)
            ]
        )


def held(ring, end):
    """The ring's rows in position order, `[max(0, end - RING), end)`."""
    positions = np.arange(max(0, end - RING), end)
    return ring[:, positions % RING]


# ---- one run -----------------------------------------------------------------


class Run:
    """One P over `requests`: `(name, tokens, after, gap)`, a request arriving
    `gap` passes after the one named `after` was sent (None: at pass `gap`)."""

    def __init__(self, rm, moriio, monkeypatch, umbp_pools, requests, *, on, seed=0,
                 slots=6, blocks=900, budget=16384, share=0.0, serial=False, aborts=0.0):  # fmt: skip
        monkeypatch.setenv(ON, "1" if on else "0")
        self.values, self.names = {}, {}
        self.boundaries = {}  # prefix hash -> (the prompt's values, tokens)
        self.images, self.ends, self.hits, self.chunks = {}, {}, {}, {}
        self.behind = self.ahead = self.restores = self.several = self.passes = 0
        self.budget, self.aborts, self.aborted = budget, aborts, set()
        self.worker = Worker(
            rm, monkeypatch, slots=slots, blocks=blocks, budget=budget, watch=self
        )
        umbp_pools(fetch=True, parts=1)
        connector = moriio.MoRIIOConnectorScheduler(_connector_config())
        monkeypatch.setattr(fc, "get_kvconnector", lambda *a: connector)
        self.sched = Scheduler(
            _config(slots, blocks, budget),
            state_runtime=StateRuntime(
                self.worker.builder.state_transfer(), self.worker.spec
            ),
        )
        self.bm = self.sched.block_manager
        self.other = BlockManager(
            MockConfig(
                kv_cache_block_size=BLOCK, num_kvcache_blocks=2 * blocks,
                enable_prefix_caching=True,
            )
        )  # fmt: skip
        self.run(requests, random.Random(seed), share, serial)

    # What the stream does at the points the run is checked at.
    def restored(self, worker, batch):
        ops = batch.state_maintenance_ops.checkpoint_restores
        hashes = {
            r.unit_ids: r.prefix_hash
            for r in self.bm.paged_state_checkpoints.store.records.values()
        }
        for op in ops:
            values, tokens = self.boundaries[hashes[op.unit_ids]]
            worker.stream.put(
                lambda op=op, v=values, b=tokens: self.check(
                    worker.ring(op.dst_slot), v, b, b
                )
            )

    def stored(self, worker, batch):
        for op in (*batch.state_maintenance_ops.checkpoint_stores,
                   *batch.stores_behind_forward):  # fmt: skip
            h = self.hash_of[op.unit_ids, batch.run_pass]
            values, tokens = self.boundaries[h]
            image = worker.image(op.unit_ids)
            self.check(image, values, tokens, tokens)
            self.images.setdefault(h, (tokens, image))

    def check(self, ring, values, boundary, end):
        """`ring` holds every row a resume at `boundary` reads."""
        at = np.arange(max(0, boundary - WINDOW), end)
        for r in ring:
            np.testing.assert_array_equal(r[at % RING], values[at])

    def send(self, name, seq, mark):
        """The decode instance reads the ring some passes after the ready mark."""
        worker = self.worker
        worker.stream.run_to(mark)
        ring, values = worker.ring(seq.state_slot), self.values[seq.id]
        end = seq.num_prompt_tokens
        # The draft's first row is the token after the prompt.
        first = max(0, (end - WINDOW + 1) // M31.read_page * M31.read_page)
        for r in ring:
            np.testing.assert_array_equal(
                r[np.arange(first, end) % RING], values[first:]
            )
        self.ends[name] = held(ring, end)
        self.sched._update_from_kv_xfer_finished(
            KVConnectorOutput(finished_sending={seq.id})
        )
        assert not seq.block_table

    def arrive(self, name, tokens):
        seq = Sequence(
            list(tokens), BLOCK, SamplingParams(max_tokens=1), has_per_req_cache=True
        )
        values = self.values[seq.id] = prefix_values(tokens)
        self.names[seq.id] = name
        blocks = len(tokens) // BLOCK
        for i, h in enumerate(chained_block_hashes(list(tokens), BLOCK, 0, blocks, -1)):
            self.boundaries.setdefault(h, (values, (i + 1) * BLOCK))
        self.sched.add(seq)
        return seq

    def publish_elsewhere(self, tokens, share, rng):
        """Another rank computed a part of the prompt (its KV, no ring)."""
        if rng.random() < share:
            seq = Sequence(list(tokens[: rng.randrange(1, len(tokens) + 1)]), BLOCK)
            hit = self.other.can_allocate(seq)
            if hit >= 0 and self.other.allocate(seq, hit):
                self.other.hash_blocks(seq, len(seq.token_ids))
                self.other.deallocate(seq)
                self.settle(self.other)

    @staticmethod
    def settle(bm):
        pool = bm.kv.umbp
        pool.flush()
        pool._client.commit(pool.pool_id, time.monotonic_ns())

    def run(self, requests, rng, share, serial):
        sched, worker = self.sched, self.worker
        todo = {name: (tokens, after, gap) for name, tokens, after, gap in requests}
        sent_at, sending, live = {}, {}, {}
        self.hash_of = {}
        for step in range(20000):
            if not todo and not live and not sending:
                break
            for name, (tokens, after, gap) in list(todo.items()):
                if serial and (live or sending):
                    break
                if after is not None and after not in sent_at:
                    continue
                if step < gap + (0 if after is None else sent_at[after]) and not serial:
                    continue
                self.publish_elsewhere(tokens, share, rng)
                live[self.arrive(name, tokens).id] = name
                del todo[name]
            for name, (seq, mark, due) in list(sending.items()):
                if step >= due:
                    self.send(name, seq, mark)
                    sent_at[name] = step
                    del sending[name]
            self.bm.kv.poll_fetches()
            self.abort_one(live, rng)
            result = sched.schedule()
            for seq in sched.take_rejected():
                sent_at[live.pop(seq.id)] = step
            if result is None or result[0] is None or not result[0].req_ids:
                self.bm.complete_previous_checkpoint_batch()
                self.settle(self.bm)
                continue
            batch, seqs = result
            self.note_pass(batch, seqs)
            self.abort_one(live, rng)  # its forward runs all the same
            out = worker.runner.forward(batch)
            finished = sched.postprocess(list(seqs.values()), out, None, batch)
            for seq in finished:
                name = live.pop(seq.id)
                if name in self.aborted:
                    sent_at[name] = step
                    continue
                sending[name] = (seq, worker.ready, step + rng.randrange(4))
            # The device gets somewhere between here and the last thing issued.
            stream = worker.stream
            stream.run_to(rng.randint(stream.done, stream.issued))
            self.settle(self.bm)
        else:
            pytest.fail("the run did not end")
        worker.stream.run_to(worker.stream.issued)
        assert self.bm.state.num_free() == self.bm.num_state_slots
        assert not self.bm.paged_state_checkpoints._pending
        self.funnel = self.bm.checkpoint_funnel()
        for bm in (self.bm, self.other):  # the next run's ranks find nothing here
            bm.kv.clear_index()

    def abort_one(self, live, rng):
        ids = [i for i, name in live.items() if name not in self.aborted]
        if ids and rng.random() < self.aborts:
            seq_id = rng.choice(ids)
            self.aborted.add(live[seq_id])
            assert self.sched.abort_request(seq_id)

    def note_pass(self, batch, seqs):
        self.passes += 1
        batch.run_pass = self.passes
        assert batch.total_tokens_num == sum(batch.num_scheduled_tokens) <= self.budget
        behind = batch.stores_behind_forward
        ops = (*batch.state_maintenance_ops.checkpoint_stores, *behind)
        self.behind += len(behind)
        self.ahead += len(ops) - len(behind)
        self.restores += len(batch.state_maintenance_ops.checkpoint_restores)
        self.several += batch.final_prefill_requests() > 1
        for record in self.bm.paged_state_checkpoints.store.records.values():
            self.hash_of[record.unit_ids, self.passes] = record.prefix_hash
        for i, (r, seq) in enumerate(seqs.items()):
            start, n = int(batch.num_cached_tokens[i]), int(
                batch.num_scheduled_tokens[i]
            )
            assert n > 0
            name = self.names[r]
            done = self.chunks.setdefault(name, [])
            if done:
                assert start == done[-1][1]
            else:
                self.hits[name] = start
            done.append((start, start + n))
            assert batch.is_final_chunk[i] == (start + n == seq.num_prompt_tokens)


def _connector_config():
    return types.SimpleNamespace(
        kv_transfer_config={
            "kv_role": "kv_producer", "kv_connector": "moriio", "protocol": "fabric",
            "moriio_mode": "write", "handshake_port": 7301,
        },
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        parallel_config=types.SimpleNamespace(
            data_parallel_size=1, data_parallel_rank=0
        ),
        kv_cache_block_size=BLOCK,
        decode_context_parallel_size=1,
        state_transfer_slots=0,
        speculative_config=None,
    )  # fmt: skip


def _config(slots=6, blocks=900, budget=16384, **changes):
    return MockConfig(
        **{
            "kv_cache_block_size": BLOCK,
            "num_kvcache_blocks": blocks,
            "enable_prefix_caching": True,
            "max_num_seqs": slots,
            "max_num_batched_tokens": budget,
            "max_model_len": 1 << 20,
            "pool_entries": {"state": slots},
            "state_checkpoint_interval_tokens": -1,
            "state_rebuild": REBUILD,
            "kv_transfer_config": {"kv_role": "kv_producer"},
            "speculative_config": types.SimpleNamespace(
                use_dspark=lambda: True, num_speculative_tokens=7
            ),
            **changes,
        }
    )


def conversations(seed, n=8, turns=5, longest=14000):
    """Prompts that grow turn by turn, some on a block boundary, one token past
    one or the same again; two heads several conversations start with."""
    rng = random.Random(seed)
    heads = [[rng.randrange(1, 9999) for _ in range(rng.randrange(1, 3000))]
             for _ in range(2)]  # fmt: skip
    out = []
    for c in range(n):
        text = list(rng.choice(heads)) if rng.random() < 0.6 else []
        after = None
        for t in range(turns):
            grow = rng.choice(
                [
                    rng.randrange(1, longest if t == 0 else 6000),
                    rng.randrange(1, 140),
                    0,
                ]
                if t
                else [rng.randrange(1, longest), rng.randrange(1, 400)]
            )
            text = text + [rng.randrange(1, 9999) for _ in range(grow)]
            snap = rng.randrange(4)
            if snap < 2:  # to a boundary, or a token past it
                fill = -len(text) % BLOCK + (snap if text else 1)
                text += [rng.randrange(1, 9999) for _ in range(fill)]
            text = text or [5]
            out.append((f"c{c}t{t}", list(text), after, rng.randrange(4)))
            after = f"c{c}t{t}"
            if rng.random() < 0.2:  # the turn is written again from inside
                text = text[: rng.randrange(1, len(text) + 1)]
    return out


# ---- the two paths leave the same --------------------------------------------


@pytest.mark.parametrize("seed", range(6))
def test_both_paths_leave_the_same_images_and_rings(
    rm, moriio, monkeypatch, umbp_pools, seed
):
    rng = random.Random(100 + seed)
    # Past 0 some anchors lie further back than the ring's spare block.
    monkeypatch.setenv("ATOM_STATE_CHECKPOINT_END_MARGIN", str(60 * (seed % 2)))
    kw = {
        "seed": seed,
        "slots": rng.choice([2, 4, 8]),
        "blocks": rng.choice([330, 600, 1200]),
        "budget": rng.choice([2048, 6144, 16384]),
        "share": rng.choice([0.0, 0.4]),
        "aborts": rng.choice([0.0, 0.05]),
    }
    requests = conversations(seed)
    two, one = (
        Run(rm, moriio, monkeypatch, umbp_pools, requests, on=on, **kw)
        for on in (False, True)
    )
    assert two.behind == 0 < two.ahead
    assert one.behind > 0
    lengths = {name: len(tokens) for name, tokens, _, _ in requests}
    for run in (two, one):
        assert run.ends.keys() == lengths.keys() - run.aborted
        assert all(run.chunks[name][-1][1] == lengths[name] for name in run.ends)
    for h in two.images.keys() & one.images.keys():
        (b, a), (b1, z) = two.images[h], one.images[h]
        assert b == b1
        # Bytes: the window behind the boundary. `check` held each to the values.
        at = np.arange(max(0, b - WINDOW), b) % RING
        np.testing.assert_array_equal(a[:, at], z[:, at])
    for name in two.ends.keys() & one.ends.keys():
        end, a, z = lengths[name], two.ends[name], one.ends[name]
        first = max(0, (end - WINDOW + 1) // M31.read_page * M31.read_page)
        np.testing.assert_array_equal(a[:, first - end :], z[:, first - end :])
        if two.hits[name] == one.hits[name] == 0:
            np.testing.assert_array_equal(a, z)  # the whole ring


def test_one_prompt_at_a_time_gets_the_same_hits_in_fewer_passes(
    rm, moriio, monkeypatch, umbp_pools
):
    requests = conversations(11, n=6, turns=6)
    two, one = (
        Run(rm, moriio, monkeypatch, umbp_pools, requests, on=on, serial=True,
            blocks=3000)
        for on in (False, True)
    )  # fmt: skip
    assert one.hits == two.hits and any(one.hits.values())
    assert one.images.keys() == two.images.keys()
    joined = 0
    for name, chunks in two.chunks.items():
        if len(chunks) > 1 and chunks[-1][0] % BLOCK == 0:
            whole = chunks[:-2] + [(chunks[-2][0], chunks[-1][1])]
            if whole[-1][1] - whole[-1][0] <= two.budget:
                joined += 1
                chunks = whole
        assert one.chunks[name] == chunks, name
    assert joined > len(requests) // 2
    assert two.passes - one.passes == joined == one.behind
    # The image differs from the boundary's own in the ring's spare block alone,
    # and there only where the prompt's last tokens lie.
    differ = 0
    for h, (b, a) in two.images.items():
        z = one.images[h][1]
        rows = np.flatnonzero((a != z).any(axis=0))
        differ += len(rows) > 0
        assert np.isin(rows, (b + np.arange(BLOCK)) % RING).all()
    assert differ


def test_the_draft_reads_no_row_that_differs(rm):
    """The draft's own window read, resumed one token past the boundary: the
    lowest row it reaches is the first an image of either path holds."""
    for boundary in (WINDOW, WINDOW + BLOCK, 57 * BLOCK):
        lowest = []
        for end in (boundary + 1, boundary + 17, boundary + BLOCK):
            rows = M31.lookahead + 2
            pages = (end + rows) // 16 + 2
            tables = torch.empty(rows, pages, dtype=torch.int32)
            rm.window_rows(
                torch.arange(2 * pages, dtype=torch.int32),
                torch.tensor([end + rows], dtype=torch.int32),
                torch.arange(end, end + rows),
                torch.zeros(rows, dtype=torch.int64),
                WINDOW, rows,
                torch.empty(rows, dtype=torch.int64),
                tables,
                torch.empty(rows, dtype=torch.int32),
            )  # fmt: skip
            lowest.append(int(tables[:, 0].min()) * 16)
        assert min(lowest) == boundary - WINDOW


# ---- where the last block keeps a forward of its own ---------------------------


def _scheduler(monkeypatch, umbp_pools, *, on=True, margin=0, now=True, **changes):
    monkeypatch.setenv(ON, "1" if on else "0")
    monkeypatch.setenv("ATOM_DSPARK_PD_IMMEDIATE_OUTPUT", "1" if now else "0")
    monkeypatch.setenv("ATOM_STATE_CHECKPOINT_END_MARGIN", str(margin))
    umbp_pools(fetch=True, parts=1)
    monkeypatch.setattr(fc, "get_kvconnector", lambda *a: None)
    spec = PagedStateCheckpointSpec(
        10, 45, "dspark-window-v1:w4096r33", image_bytes=45
    )  # fmt: skip
    return Scheduler(
        _config(**changes),
        state_runtime=StateRuntime(StateTransfer.copy(spec.layout_id), spec),
    )


def _admitted(sched, n, tokens=None):
    seq = Sequence(
        list(tokens or range(1, n + 1)), BLOCK, SamplingParams(max_tokens=1),
        has_per_req_cache=True,
    )  # fmt: skip
    bm = sched.block_manager
    assert bm.allocate(seq, bm.can_allocate(seq))
    return seq


@pytest.mark.parametrize("n", [129, 200, 255, 256, 5000, 8192, 8193])
def test_a_forward_to_the_end_passes_the_anchor(monkeypatch, umbp_pools, n):
    sched = _scheduler(monkeypatch, umbp_pools)
    bm, seq = sched.block_manager, _admitted(sched, n)
    anchor = (n - 1) // BLOCK * BLOCK
    assert seq.checkpoint_end_pos == anchor and 1 <= n - anchor <= BLOCK
    assert bm.checkpoint_cut(seq, 0, n) == 0
    assert bm.boundary_behind_end(seq, 0, n) == anchor
    # A forward that does not finish the prompt stops at the anchor, as before.
    if n - anchor > 1:
        assert bm.checkpoint_cut(seq, 0, n - 1) == anchor
        assert bm.boundary_behind_end(seq, 0, n - 1) == 0
    assert bm.checkpoint_cut(seq, 0, anchor) == anchor
    # One that starts on it has nothing to pass.
    assert bm.boundary_behind_end(seq, anchor, n) == 0


def test_no_anchor_no_store(monkeypatch, umbp_pools):
    sched = _scheduler(monkeypatch, umbp_pools)
    for n in (1, 127, 128):
        seq = _admitted(sched, n, tokens=[n] * n)
        assert seq.checkpoint_end_pos == 0
        assert sched.block_manager.checkpoint_cut(seq, 0, n) == 0
        assert sched.block_manager.store_behind_forward(seq, 0, n) is None


def test_a_boundary_too_far_behind_the_end_is_cut_at(monkeypatch, umbp_pools):
    """ATOM_STATE_CHECKPOINT_END_MARGIN moves the anchor back: past the ring's
    spare block the oldest rows of its window would be written over."""
    sched = _scheduler(monkeypatch, umbp_pools, margin=100)
    bm = sched.block_manager
    near, far = _admitted(sched, 5120 + 110), _admitted(sched, 5120 + 90)
    assert near.checkpoint_end_pos == 5120 and far.checkpoint_end_pos == 4992
    assert bm.checkpoint_cut(near, 0, near.num_tokens) == 0
    assert bm.checkpoint_cut(far, 0, far.num_tokens) == 4992
    assert bm.boundary_behind_end(far, 0, far.num_tokens) == 0


def test_a_boundary_the_state_is_not_whole_at_is_no_checkpoint(monkeypatch, umbp_pools):
    sched = _scheduler(monkeypatch, umbp_pools)
    bm, seq = sched.block_manager, _admitted(sched, 9000)
    anchor = seq.checkpoint_end_pos
    seq.offload_joint.state_floor = anchor
    assert bm.boundary_behind_end(seq, 0, 9000) == anchor
    seq.offload_joint.state_floor = anchor + 1
    assert bm.boundary_behind_end(seq, 0, 9000) == 0
    assert bm.checkpoint_cut(seq, 0, 9000) == 0


def test_a_demand_is_still_cut_at(monkeypatch, umbp_pools):
    sched = _scheduler(monkeypatch, umbp_pools)
    bm, seq = sched.block_manager, _admitted(sched, 9000)
    seq.checkpoint_demand_pos = 10 * BLOCK
    assert bm.checkpoint_cut(seq, 0, 9000) == 10 * BLOCK
    assert bm.checkpoint_cut(seq, 10 * BLOCK, 9000) == 0
    assert bm.boundary_behind_end(seq, 10 * BLOCK, 9000) == seq.checkpoint_end_pos
    # Past the anchor, where the image would be of an older boundary.
    seq = _admitted(sched, 41 * BLOCK)
    assert bm.boundary_behind_end(seq, 0, 41 * BLOCK) == 40 * BLOCK
    seq.checkpoint_demand_pos = 41 * BLOCK
    assert bm.boundary_behind_end(seq, 0, 41 * BLOCK) == 0


def test_a_prompt_with_tokens_of_its_own_answer_is_cut(monkeypatch, umbp_pools):
    """Re-admitted after a preemption: its prefill runs past the prompt."""
    sched = _scheduler(monkeypatch, umbp_pools)
    bm, seq = sched.block_manager, _admitted(sched, 5000)
    seq.append_token(7)
    assert bm.boundary_behind_end(seq, 0, 5001) == 0
    assert bm.checkpoint_cut(seq, 0, 5001) == seq.checkpoint_end_pos


@pytest.mark.parametrize("room", [0, 40])
def test_the_budget_decides_where_the_last_block_goes(monkeypatch, umbp_pools, room):
    """A pass with room for the block before the last alone stops there and
    keeps its image ahead of the next forward, as it did."""
    n = 1000
    sched = _scheduler(
        monkeypatch, umbp_pools, max_num_batched_tokens=n - 104 + 64 + room
    )
    seq = Sequence(
        list(range(n)), BLOCK, SamplingParams(max_tokens=1), has_per_req_cache=True
    )
    sched.add(seq)
    batch, seqs = sched.schedule()
    assert batch.total_tokens_num <= sched.max_num_batched_tokens
    if room:
        assert list(batch.num_scheduled_tokens) == [n]
        (op,) = batch.stores_behind_forward
        assert op.src_slot == seq.state_slot
        assert not batch.state_maintenance_ops.checkpoint_stores
        return
    assert list(batch.num_scheduled_tokens) == [7 * BLOCK]
    assert batch.stores_behind_forward == ()
    out = ScheduledBatchOutput([seq.id], [], None, None, None)
    sched.postprocess(list(seqs.values()), out, None, batch)
    batch, _ = sched.schedule()
    assert list(batch.num_scheduled_tokens) == [n - 7 * BLOCK]
    assert len(batch.state_maintenance_ops.checkpoint_stores) == 1
    assert batch.stores_behind_forward == ()


def test_the_image_is_ready_a_pass_later_and_stored_once(monkeypatch, umbp_pools):
    sched = _scheduler(monkeypatch, umbp_pools)
    cache = sched.block_manager.paged_state_checkpoints
    n = 5000
    twins = [
        Sequence(list(range(n)), BLOCK, SamplingParams(max_tokens=1),
                 has_per_req_cache=True)
        for _ in range(2)
    ]  # fmt: skip
    for seq in twins:
        sched.add(seq)
    batch, seqs = sched.schedule()
    assert list(batch.num_scheduled_tokens) == [n, n]
    assert len(batch.stores_behind_forward) == 1  # the second finds it pending
    (h,) = cache.store._pending_by_hash
    assert not cache.contains(h)
    assert h == chained_block_hashes(list(range(n)), BLOCK, 0, 39, -1)[-1]
    out = ScheduledBatchOutput(
        list(batch.req_ids), [(7,)] * 2, None, None, None
    )  # fmt: skip
    assert len(sched.postprocess(list(seqs.values()), out, None, batch)) == 2
    sched.add(
        Sequence(list(range(n + 50)), BLOCK, SamplingParams(max_tokens=1),
                 has_per_req_cache=True)
    )  # fmt: skip
    batch, _ = sched.schedule()
    assert cache.contains(h)
    # The next turn resumes from it in the very next pass.
    (restore,) = batch.state_maintenance_ops.checkpoint_restores
    assert list(batch.num_scheduled_tokens) == [n + 50 - 39 * BLOCK]
    assert restore.unit_ids == cache.store.records[0].unit_ids
    fates = sched.block_manager.state_checkpoint_fates()
    assert fates["checkpoints_behind_end"] == 1 + len(batch.stores_behind_forward)


def test_a_pool_with_no_units_drops_the_image_alone(monkeypatch, umbp_pools):
    sched = _scheduler(monkeypatch, umbp_pools)
    store = sched.block_manager.paged_state_checkpoints.store
    monkeypatch.setattr(store, "begin_store", lambda *a: None)
    seq = Sequence(
        list(range(700)), BLOCK, SamplingParams(max_tokens=1), has_per_req_cache=True
    )
    sched.add(seq)
    batch, _ = sched.schedule()
    assert list(batch.num_scheduled_tokens) == [700]
    assert batch.stores_behind_forward == ()
    assert sched.block_manager.paged_state_checkpoints.checkpoints_dropped == 1


def test_a_prompt_with_media_runs_whole_and_keeps_nothing(monkeypatch, umbp_pools):
    sched = _scheduler(monkeypatch, umbp_pools)
    seq = _admitted(sched, 700)
    seq.multimodal_data = {}
    assert sched._requires_atomic_prefill(seq)
    assert sched._stores_behind_forward([seq], [700], [0]) == ()


# ---- off, and where it does not apply ------------------------------------------


OFF = {
    "unset": {"on": False},
    "no producer": {"kv_transfer_config": {}},
    "a producer that defers its token": {"now": False},
    "a pipeline": {"pipeline_parallel_size": 2},
    "a state no prefill rebuilds": {"state_rebuild": None},
    "a ring without a spare block": {"state_rebuild": StateRebuild(4096, 4096)},
    "no prefix cache": {"enable_prefix_caching": False},
}


@pytest.mark.parametrize("why", OFF)
def test_where_it_does_not_apply_every_forward_ends_on_the_anchor(
    monkeypatch, umbp_pools, why
):
    sched = _scheduler(monkeypatch, umbp_pools, **OFF[why])
    bm = sched.block_manager
    assert bm.behind_end_tokens == 0
    if why == "no prefix cache":
        return
    seq = _admitted(sched, 5000)
    assert bm.checkpoint_cut(seq, 0, 5000) == seq.checkpoint_end_pos == 4992
    sched = _scheduler(monkeypatch, umbp_pools, **OFF[why])
    sched.block_manager.store_behind_forward = lambda *a: pytest.fail("asked")
    sched.add(Sequence(list(range(5000)), BLOCK, has_per_req_cache=True))
    batch, _ = sched.schedule()
    assert "stores_behind_forward" not in vars(batch)
    assert list(batch.num_scheduled_tokens) == [4992]


def test_a_state_read_inside_a_forward_is_left_alone(monkeypatch, umbp_pools):
    sched = _scheduler(monkeypatch, umbp_pools)
    bm = sched.block_manager
    bm.behind_end_tokens = 0
    monkeypatch.setattr(bm.paged_state_checkpoints, "readable_midstep", True)
    assert "read inside" in bm.join_last_block() and not bm.behind_end_tokens
    monkeypatch.setattr(bm.paged_state_checkpoints, "readable_midstep", False)
    bm.state_offload = object()
    assert "offload" in bm.join_last_block() and not bm.behind_end_tokens


# ---- the runner ------------------------------------------------------------------


def _step(monkeypatch, rm):
    watch = types.SimpleNamespace(
        values=[np.zeros(300, np.int64)], restored=lambda *a: None, stored=lambda *a: 0
    )
    worker = Worker(rm, monkeypatch, slots=2, blocks=20, budget=512, watch=watch)
    copy = worker.builder.execute_paged_state_copies

    def copies(stores, restores, descriptor_slot=0):
        worker.calls.append(f"copy {len(stores)} at {descriptor_slot}")
        copy(stores, restores, descriptor_slot)

    worker.builder.execute_paged_state_copies = copies
    seq = Sequence(list(range(300)), BLOCK, has_per_req_cache=True)
    seq.state_slots = [1]
    batch = ScheduledBatch({0: seq}, [300], 300, 300, 0, 1, 1, 0, is_final_chunk=[True])
    batch.req_ids = [0]
    return worker, batch


def _op(worker):
    return CheckpointStoreOp(1, (1, 2, 3, 4, 5), worker.spec.op_bytes,
                             worker.spec.layout_id)  # fmt: skip


def test_the_copy_runs_behind_the_context_write_and_ahead_of_the_fences(
    monkeypatch, rm
):
    worker, batch = _step(monkeypatch, rm)
    worker.runner.forward(batch)
    assert worker.calls == ["model", "context", "fence"]
    batch.stores_behind_forward = (_op(worker),)
    worker.runner._draft_kv_pending = None
    joined = worker.runner._join_draft_kv
    worker.runner._join_draft_kv = lambda: worker.calls.append("join") or joined()
    worker.runner.forward(batch)
    at = STORES_BEHIND_DESCRIPTORS
    assert worker.calls == [
        "model",
        "context",
        "join",
        f"copy 1 at {at}",
        "join",
        "fence",
    ]


def test_its_descriptor_waits_for_no_other_and_the_batch_carries_it(monkeypatch, rm):
    """A store ahead of the forward and one behind it, both still queued: two
    images, the first of the ring before the step and the second after it."""
    from dataclasses import replace

    worker, batch = _step(monkeypatch, rm)
    worker.watch.values = [np.arange(1000, 1300)]
    ahead = _op(worker)
    behind = replace(ahead, unit_ids=(6, 7, 8, 9, 10))
    batch.state_maintenance_ops = StateMaintenanceOps(checkpoint_stores=(ahead,))
    batch.stores_behind_forward = (behind,)
    before = worker.ring(1)
    worker.runner.forward(pickle.loads(pickle.dumps(batch)))
    assert worker.stream.done == 0 and worker.staging.waits == []
    worker.stream.run_to(worker.stream.issued)
    np.testing.assert_array_equal(worker.image(ahead.unit_ids), before)
    after = worker.image(behind.unit_ids)
    np.testing.assert_array_equal(after, worker.ring(1))
    np.testing.assert_array_equal(after[:, :300], [range(1000, 1300)] * 2)
    np.testing.assert_array_equal(after[:, 300:], before[:, 300:])


def test_a_step_that_wrote_no_state_stores_none(monkeypatch, rm):
    worker, batch = _step(monkeypatch, rm)
    batch.stores_behind_forward = (_op(worker),)
    batch.is_dummy_run = True
    with pytest.raises(RuntimeError, match="wrote no state"):
        worker.runner.forward(batch)


def test_warmup_sets_the_second_descriptor_aside(monkeypatch, rm):
    for on in ("0", "1"):
        monkeypatch.setenv(ON, on)
        worker, _ = _step(monkeypatch, rm)
        worker.builder.warmup_per_req_cache()
        want = [0] if on == "0" else [0, STORES_BEHIND_DESCRIPTORS]
        assert list(worker.staging.slots) == want


def test_the_option_is_documented_and_off(monkeypatch):
    import pathlib

    from atom.utils import envs

    doc = pathlib.Path(__file__).parents[1] / "docs" / "environment_variables.md"
    assert ON in doc.read_text()
    monkeypatch.delenv(ON, raising=False)
    assert not envs.ATOM_PREFILL_JOIN_LAST_BLOCK
