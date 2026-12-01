# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Kimi-K3's prefill node with a UMBP tier, end to end on CPU (#855 phase 2).

The K3 prefill node is PP8 x TP1 and runs ``multi[P/D producer, umbp_store]``.
A K3 prefix resumes only where both its MLA KV and the KDA state at its
boundary exist, on every stage. One prompt goes all the way round:

1. it is prefilled; its prompt-end anchor checkpoint lands in the checkpoint
   store, one image per stage under one entry;
2. its MLA rows and its anchor image leave HBM for the UMBP server: at READY
   (eager) or as HBM demotes the anchor's block (lazy). Each stage stores its
   own layers' rows and its own image under its own keys;
3. a filler evicts its blocks, and the HBM copy of the image with them;
4. the prompt comes back with a new turn. Its lookup finds the rows past the
   KV-resident prefix on every stage, the joint gate puts the boundary at
   the anchor whose image the tier holds, the KV leg loads the rows up to it
   and the state leg the image, and the forward resumes on exactly what its
   prefix left: every block and the Active Slot, on every stage.

Real:
- the `Scheduler` and `BlockManager`, with the PAGE checkpoint store of a PP
  run (one image an entry), the `StateOffloadIndex` and the joint gate;
- the UMBP K3 scheduler under `multi`;
- the PP head's poll and `PPKVAggregator`, which complete a save, a load and
  every state report only once all eight stages reported it;
- eight `UMBPStoreOffloadConnector` workers, each registered on K3's real
  per-stage layout (`umbp_k3_test_support`): three 576-byte-a-token MLA rows
  a stage, the last with the five DSpark draft rows beside them, and the
  stage's KDA layers' state (9/10/10/10/9/8/8/5 layers, planes scaled down);
- the UMBP client, its calls, and the state tier's threads.

Stood in for:
- the UMBP server (``test_umbp_store_offload.FakeServer``);
- the P/D producer (it holds a sent request's blocks, as MoRIIO does);
- the GPU copies: the KV leg's in-place pack and unpack, and the runner's
  checkpoint store and restore copies, are CPU copies;
- the step's CUDA fence;
- the forward, which writes every block it completes, and the Active Slot it
  ends in, with bytes its stage and prompt prefix determine -- and checks,
  before it runs, that what it resumes on is its prefix's.

The last stage reports a step after the others, as a downstream stage does.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from conftest import MockConfig, _MockHFConfig
from kv_store_test_support import engine_config, install_fake_aiter, use_one_rank
from test_umbp_store_offload import ADDRESS, FakeServer
from umbp_k3_test_support import (
    LAYERS,
    PARTITION,
    PP,
    K3StageMemory,
    image_bytes,
    random_bytes,
    stage_spec,
)

from atom.kv_transfer.disaggregation.base import KVConnectorSchedulerBase
from atom.kv_transfer.disaggregation.multi.multi_connector import (
    MultiConnectorScheduler,
)
from atom.kv_transfer.disaggregation.types import (
    ConnectorMetadata,
    KVConnectorOutput,
    SaveSourceGroupId,
)
from atom.kv_transfer.offload import atom_lmcache_staging
from atom.kv_transfer.offload.dense import connector as dense_connector
from atom.kv_transfer.offload.dense.kv_byte_codec import DenseKVByteCodec
from atom.kv_transfer.offload.kv_store import keys
from atom.kv_transfer.offload.kv_store import pool as pool_mod
from atom.kv_transfer.offload.kv_store.keys import DIGEST_BYTES
from atom.kv_transfer.offload.kv_store.scheduler import prompt_chunk_hashes
from atom.kv_transfer.offload.metadata import LMCacheOffloadMetadata
from atom.kv_transfer.offload.umbp_store import client as umbp_client
from atom.kv_transfer.offload.umbp_store import taint
from atom.kv_transfer.offload.umbp_store.scheduler import (
    UMBPK3LazyStoreScheduler,
    UMBPK3StoreScheduler,
    make_umbp_store_scheduler,
)
from atom.kv_transfer.offload.umbp_store.worker import UMBPStoreOffloadConnector
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence, SequenceStatus
from atom.model_engine.state_runtime import StateRuntime, StateTransfer
from atom.sampling_params import SamplingParams

BLOCK = 128  # K3's KV block, and the store chunk
STEP = 4 * BLOCK  # max_num_batched_tokens
KV_BLOCKS = 10  # HBM, in blocks (one is the null block)
PROMPT = 6  # blocks per prompt
SLOTS = 4  # Active Slots
ENTRIES = 4  # checkpoint store entries, one image each


# --------------------------------------------------------------------- stand-ins
class _Producer(KVConnectorSchedulerBase):
    """A P/D producer as `multi` and the scheduler see one: it holds the blocks
    of a finished request it sends until the decode instance has read them."""

    is_producer = True

    def __init__(self):
        self.sending = set()

    def get_num_new_matched_tokens(self, seq):
        return 0, False

    def build_connector_meta(self):
        return ConnectorMetadata()

    def update_state_after_alloc(self, seq):
        pass

    def request_finished(self, seq):
        if (seq.kv_transfer_params or {}).get("do_remote_decode"):
            self.sending.add(seq.id)

    def should_defer_free(self, seq):
        return seq.id in self.sending

    def send_finished(self, req_id):
        self.sending.discard(req_id)

    def source_blocks_released(self, seq):
        pass


def _multi(*subs):
    multi = MultiConnectorScheduler.__new__(MultiConnectorScheduler)
    multi._connectors = list(subs)
    multi.is_producer = any(sub.is_producer for sub in subs)
    multi.is_offload = any(getattr(sub, "is_offload", False) for sub in subs)
    multi.cancels_undispatched_loads = multi.enable_chunked_transfer = False
    multi._load_winner = {}
    return multi


def _cpu_fences(monkeypatch):
    """The step's fence, a CUDA event recorded on the current stream, on CPU."""

    class _Fence:
        def record(self, _stream=None):
            pass

        def synchronize(self):
            pass

    monkeypatch.setattr(dense_connector.torch.cuda, "Event", _Fence)
    monkeypatch.setattr(dense_connector.torch.cuda, "current_stream", lambda: None)


class _StageReports:
    """What the PP head polls: stage 0's report through its runner manager,
    the downstream stages' through its PP transport."""

    def __init__(self):
        self.queued: list[tuple[int, KVConnectorOutput]] = []

    def post(self, stage, output):
        self.queued.append((stage, output))

    def call_func_with_aggregation(self, name):
        assert name == "async_proc_aggregation"
        local = [out for stage, out in self.queued if stage == 0]
        return local[0] if local else KVConnectorOutput()

    def recv_kv_status(self, timeout_ms=0):
        downstream = [(stage, out) for stage, out in self.queued if stage != 0]
        self.queued = []
        return downstream


def _pp_head(monkeypatch, scheduler):
    """The PP head's engine core on `scheduler`, built through its own
    `__init__` with `EngineCore`'s stood in for."""
    from aiter_stub import stubbed_aiter

    with stubbed_aiter():
        from atom.model_engine import pp_engine_core

    def core_init(self, _config, *_args):
        self.scheduler, self.kv_transfer_enabled, self.label = scheduler, True, "head"
        self.runner_mgr = SimpleNamespace(label="head")

    reports = _StageReports()
    monkeypatch.setattr(pp_engine_core.EngineCore, "__init__", core_init)
    monkeypatch.setattr(pp_engine_core, "PPStageTransport", lambda *a, **k: reports)
    config = SimpleNamespace(
        pipeline_parallel_size=PP,
        parallel_config=SimpleNamespace(
            pipeline_parallel_rank=0, pp_meta_addrs=[], pp_token_addr=""
        ),
    )
    head = pp_engine_core.PPEngineCoreProc(config, None, None)
    head.runner_mgr = reports
    return head, reports


class _Stream:
    """The forward's stream on the CPU, where a copy is done once issued."""

    device = torch.device("cpu")

    def wait_event(self, event):
        event.synchronize()

    def sync(self):
        pass


class _CpuCopies:
    """A stage's KV copies on the CPU: the KV leg's in-place calls (a K3 chunk
    fills its transfer slot exactly, so every window packs and unpacks in
    place) and the block GPU connector's staged ones. A block's bytes are its
    MLA rows' block slices in registration order, as the dense codec's."""

    has_fused_chunk_major_staging = True
    supports_strided_restore = False

    def __init__(self, memory, grid, codec):
        self._memory = memory
        self._grid = grid
        self.device = torch.device("cpu")
        self.bytes_per_block = codec.bytes_per_block
        assert self.bytes_per_block == memory.bytes_per_block
        self.gpu_staging_chunk_bytes = grid.gpu_staging_chunk_bytes
        self._source_safe = grid._source_safe_callback
        self._operation = None
        self.restored: list[int] = []

    def _ranges_to_block_ids(self, starts, ends, **kwargs):
        return self._grid._ranges_to_block_ids(starts, ends, **kwargs)

    @contextmanager
    def track_save_source(self, operation):
        previous, self._operation = self._operation, operation
        try:
            yield
        finally:
            self._operation = previous

    def batched_from_gpu(self, slots, starts, ends, *, block_ids, producer_event):
        producer_event.synchronize()
        groups = self._ranges_to_block_ids(starts, ends, block_ids=block_ids)
        for slot, start, end, blocks in sorted(
            zip(slots, starts, ends, groups, strict=True), key=lambda item: -item[1]
        ):
            self._pack(slot.tensor, blocks)
            if self._operation is not None:
                self._source_safe(SaveSourceGroupId(self._operation, ((start, end),)))

    def batched_to_gpu(self, slots, starts, ends, *, block_ids):
        groups = self._ranges_to_block_ids(starts, ends, block_ids=block_ids)
        for slot, blocks in zip(slots, groups, strict=True):
            self._unpack(slot.tensor, blocks)

    def close(self):
        self._grid.close()

    def prepare_block_id_groups(self, groups, *, device, stream):
        assert stream is not None
        return SimpleNamespace(groups=groups)

    def gpu_to_chunk_major_device_buffer_prepared(self, buf, owner, index, *, stream):
        self._pack(buf, [block for chunk in owner.groups[index] for block in chunk])

    def chunk_major_device_buffer_to_gpu_prepared(self, buf, owner, index, *, stream):
        self._unpack(buf, [block for chunk in owner.groups[index] for block in chunk])

    def _pack(self, buf, blocks):
        width = self.bytes_per_block
        assert buf.numel() >= len(blocks) * width
        for i, block in enumerate(blocks):
            buf[i * width : (i + 1) * width].copy_(self._memory.read_block(block))

    def _unpack(self, buf, blocks):
        width = self.bytes_per_block
        for i, block in enumerate(blocks):
            self._memory.write_block(block, buf[i * width : (i + 1) * width])
            self.restored.append(block)


# --------------------------------------------------------------------- config
@pytest.fixture(autouse=True)
def _process_state(monkeypatch):
    monkeypatch.setattr(taint, "_TAINTED", {})
    monkeypatch.setattr(umbp_client, "_RETAINED_CLIENTS", [])
    monkeypatch.setattr(pool_mod, "_UNSETTLED_ALLOCATIONS", [])
    # The KV leg's in-place copies need the fused staging kernels; `_CpuCopies`
    # stands in.
    monkeypatch.setattr(
        DenseKVByteCodec, "has_fused_chunk_major_staging", property(lambda _: True)
    )
    monkeypatch.setattr(
        atom_lmcache_staging, "fence_submitted_work", lambda stream: stream.sync()
    )
    monkeypatch.setenv("OFFLOAD_MIN_LOAD_TOKENS", str(BLOCK))
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", ",".join(map(str, PARTITION)))
    # The P recipe: the prompt-end anchor is the only checkpoint a prompt
    # leaves (`--state-checkpoint-interval-tokens -1`, no demand rung).
    monkeypatch.delenv("ATOM_STATE_CHECKPOINT_DEMAND", raising=False)
    monkeypatch.delenv("ATOM_STATE_CHECKPOINT_END_MARGIN", raising=False)
    use_one_rank(monkeypatch)
    install_fake_aiter(monkeypatch)
    _cpu_fences(monkeypatch)
    with mock.patch("torch.cuda.current_device", lambda: 0):
        yield


@pytest.fixture
def server(monkeypatch):
    server = FakeServer()
    monkeypatch.setattr(umbp_client, "_new_umbp_client", server.connect)
    return server


@pytest.fixture
def prefill_node(server, monkeypatch):
    nodes = []

    def build(**kwargs):
        node = _K3Node(monkeypatch, **kwargs)
        nodes.append(node)
        return node

    yield build
    for node in nodes:
        node.close()


def _extra(policy, lookup_threads):
    return {
        "umbp_store.address": ADDRESS,
        "umbp_store.chunk_tokens": BLOCK,
        "umbp_store.save_policy": policy,
        "umbp_store.lookup_threads": lookup_threads,
        "umbp_store.save_pool_mib": 4,
        "umbp_store.load_pool_mib": 4,
        "umbp_store.state_staging_mib": 1,
    }


def _stage_config(stage, extra):
    config = engine_config(
        "umbp_store",
        dict(extra),
        pp=PP,
        layers=LAYERS,
        kv_cache_block_size=BLOCK,
        max_num_batched_tokens=STEP,
        parallel_config=SimpleNamespace(
            pipeline_parallel_rank=stage,
            tensor_parallel_size_local=None,
            tensor_parallel_rank=0,
        ),
    )
    config.hf_config.model_type = "kimi_linear"
    return config


def _engine(extra, entries):
    """The head's `Scheduler`: K3's checkpoint store of `entries` images."""
    hf = _MockHFConfig(architectures=["KimiLinearForCausalLM"])
    hf.model_type = "kimi_linear"
    config = MockConfig(
        enable_prefix_caching=True,
        num_kvcache_blocks=KV_BLOCKS,
        kv_cache_block_size=BLOCK,
        max_num_batched_tokens=STEP,
        max_model_len=10**6,
        hf_config=hf,
        kv_transfer_config={
            "kv_connector": "umbp_store",
            "kv_role": "offload",
            "kv_connector_extra_config": dict(extra),
        },
        pool_entries={"state": SLOTS, "state_checkpoint": entries},
        pool_entries_per_req={"state": 1},
        state_checkpoint_interval_tokens=-1,
        state_checkpoint_demand=False,
    )
    spec = stage_spec(0)
    # The transfer config is the BlockManager's (its state index); the
    # connector is the node's own `multi`, set once the scheduler is built.
    with mock.patch(
        "atom.utils.forward_context.get_kvconnector", lambda *_a, **_k: None
    ):
        return Scheduler(
            config,
            state_runtime=StateRuntime(
                transfer=StateTransfer.copy(spec.layout_id), checkpoint_spec=spec
            ),
        )


# --------------------------------------------------------------------- the node
class _K3Stage:
    """One PP stage: K3's memory of the stage and its umbp_store worker."""

    def __init__(self, stage, extra, entries):
        self.index = stage
        self.memory = K3StageMemory(
            stage, block=BLOCK, kv_blocks=KV_BLOCKS, slots=SLOTS, entries=entries
        )
        self.worker = UMBPStoreOffloadConnector(_stage_config(stage, extra))
        self.worker.register_kv_caches(
            self.memory.kv_caches, self.memory.transfer_tensors, num_blocks=KV_BLOCKS
        )
        self.copies = _CpuCopies(
            self.memory, self.worker._gpu_connector, self.worker._codec
        )
        self.worker._gpu_connector = self.worker._codec = self.copies
        self.worker.set_forward_stream(_Stream())
        self.state = self.worker._state_tier.codec
        self._kv: dict[tuple, torch.Tensor] = {}
        self._images: dict[tuple, torch.Tensor] = {}

    def kv_image(self, prefix: tuple) -> torch.Tensor:
        """What this stage's forward leaves in the block that ends `prefix`."""
        image = self._kv.get(prefix)
        if image is None:
            image = random_bytes(
                self.memory.bytes_per_block, hash(("kv", self.index, prefix))
            )
            self._kv[prefix] = image
        return image

    def state_image(self, prefix: tuple) -> torch.Tensor:
        """What this stage's KDA state is once a forward has consumed `prefix`."""
        image = self._images.get(prefix)
        if image is None:
            image = random_bytes(
                self.memory.image_bytes, hash(("state", self.index, prefix))
            )
            self._images[prefix] = image
        return image


def _block_prefix(seq, block: int) -> tuple:
    return tuple(seq.token_ids[: (block + 1) * BLOCK])


class _K3Node:
    """The PP8 prefill node: the head's scheduler and poll, and eight stages."""

    def __init__(self, monkeypatch, *, policy, lookup_threads=1, entries=ENTRIES):
        extra = _extra(policy, lookup_threads)
        self.stages = [_K3Stage(stage, extra, entries) for stage in range(PP)]
        self.sched = make_umbp_store_scheduler(_stage_config(0, extra))
        expected = (
            UMBPK3LazyStoreScheduler if policy == "lazy" else UMBPK3StoreScheduler
        )
        assert type(self.sched) is expected
        self.producer = _Producer()
        self.connector = _multi(self.producer, self.sched)
        self.engine = _engine(extra, entries)
        self.engine.kv_connector = self.connector
        self.connector.bind_block_manager(self.engine.block_manager)
        self.bm = self.engine.block_manager
        self.head, self.reports = _pp_head(monkeypatch, self.engine)
        self.namespace = self.stages[0].worker._namespace
        self.loads, self.saves = [], []
        self.state_loads, self.state_stores, self.touches = [], [], []
        # (seq id, resumed at, KV held, state held) per prefill forward that
        # resumed past token 0.
        self.resumes: list[tuple[int, int, bool, bool]] = []
        # seq id -> its prompt-end anchor, in tokens.
        self.anchors: dict[int, int] = {}
        self._late = KVConnectorOutput()

    def close(self):
        for stage in self.stages:
            stage.worker.close()
        self.sched._lookup_client.close()

    # -- keys ----------------------------------------------------------------
    def kv_key(self, stage: int, digest: bytes) -> str:
        [key] = keys.chunk_keys(self.namespace, stage, PP, digest, 0, 1)
        return key

    def anchor(self, seq) -> tuple[int, int]:
        """`seq`'s prompt-end anchor, as admission placed it (the sequence
        forgets it once freed): (tokens, the block hash it is filed under)."""
        tokens = self.anchors.get(seq.id, 0)
        assert tokens > 0 and tokens % BLOCK == 0
        chain = self.bm.prefix_hash_chain(seq, [], tokens // BLOCK)
        return tokens, chain[-1]

    # -- one engine step -------------------------------------------------------
    def step(self) -> None:
        result = self.engine.schedule()
        if result is None or result[0] is None:
            idle = self.connector.has_pending_work()
            meta = self.connector.build_connector_meta() if idle else None
        else:
            batch, seqs = result
            self._maintain(batch.state_maintenance_ops)
            self._forward(batch, seqs)
            self.engine.postprocess(
                list(seqs.values()),
                ScheduledBatchOutput(
                    req_ids=list(seqs),
                    token_ids=[(7,)] * len(seqs),
                    num_rejected=None,
                    num_bonus=None,
                    draft_token_ids=None,
                ),
                batch=batch,
            )
            meta = batch.connector_meta_output
        for sub in getattr(meta, "metas", None) or ([meta] if meta else []):
            if isinstance(sub, LMCacheOffloadMetadata):
                self._run(sub)
        self._report()
        self._answer_lookups()

    def _maintain(self, ops) -> None:
        """The runner's checkpoint copies, before the batch's forward: a store
        copies an Active Slot into its checkpoint store entry, a restore an
        entry into an Active Slot -- on every stage, each its own image."""
        if ops is None:
            return
        assert not ops.relocations
        for op in ops.checkpoint_stores:
            assert op.step == -1 and op.scratch_slot == -1 and len(op.unit_ids) == 1
            for stage in self.stages:
                memory = stage.memory
                memory.write_entry(op.unit_ids[0], memory.read_slot(op.src_slot))
        for op in ops.checkpoint_restores:
            for stage in self.stages:
                memory = stage.memory
                memory.write_slot(op.dst_slot, memory.read_entry(op.unit_ids[0]))

    def _forward(self, batch, seqs) -> None:
        """Check what a resuming prefill reads, then write what it leaves."""
        for seq, n in zip(seqs.values(), batch.num_scheduled_tokens, strict=True):
            if seq.checkpoint_end_pos:
                self.anchors[seq.id] = int(seq.checkpoint_end_pos)
            lo = int(seq.num_cached_tokens)
            end = lo + int(n)
            if lo > 0 and lo < seq.num_prompt_tokens:
                self._check_resume(seq, lo)
            for j in range(lo // BLOCK, end // BLOCK):
                for stage in self.stages:
                    stage.memory.write_block(
                        seq.block_table[j], stage.kv_image(_block_prefix(seq, j))
                    )
            for stage in self.stages:
                stage.memory.write_slot(
                    seq.state_slot, stage.state_image(tuple(seq.token_ids[:end]))
                )

    def _check_resume(self, seq, lo: int) -> None:
        kv_ok = all(
            torch.equal(
                stage.memory.read_block(seq.block_table[j]),
                stage.kv_image(_block_prefix(seq, j)),
            )
            for j in range(lo // BLOCK)
            for stage in self.stages
        )
        state_ok = all(
            torch.equal(
                stage.memory.read_slot(seq.state_slot),
                stage.state_image(tuple(seq.token_ids[:lo])),
            )
            for stage in self.stages
        )
        self.resumes.append((seq.id, lo, kv_ok, state_ok))

    def _run(self, meta) -> None:
        """Every stage takes the step's metadata and runs its transfers."""
        for req in meta.requests:
            if req.load_spec is not None:
                self.loads.append(req)
                self._garble_blocks(req)
            if req.save_spec is not None:
                self.saves.append(req)
        for load in meta.state_loads:
            self.state_loads.append(load)
            self._garble_slot(load[2])
        self.state_stores.extend(meta.state_stores)
        self.touches.extend(meta.state_touches)
        for stage in self.stages:
            stage.worker.start_load_kv(meta)
            stage.worker.wait_for_requests([req.req_id for req in meta.requests])
            stage.worker._state_tier.drain()

    def _garble_blocks(self, load) -> None:
        """A load's blocks hold another prompt's bytes until it fills them."""
        spec = load.load_spec
        first, end = (
            spec.hbm_cached_tokens // BLOCK,
            spec.lmcache_cached_tokens // BLOCK,
        )
        for block in load.block_ids[first:end]:
            for stage in self.stages:
                stage.memory.write_block(
                    block,
                    torch.full(
                        (stage.memory.bytes_per_block,), 0xA5, dtype=torch.uint8
                    ),
                )

    def _garble_slot(self, slot) -> None:
        """A state load's Active Slot holds its previous tenant's state."""
        for stage in self.stages:
            stage.memory.write_slot(
                slot, torch.full((stage.memory.image_bytes,), 0x5A, dtype=torch.uint8)
            )

    def _report(self) -> None:
        """Hand the head each stage's report; the last stage's comes a step late."""
        outputs = [stage.worker.get_finished() for stage in self.stages]
        outputs[-1], self._late = self._late, outputs[-1]
        for stage, output in zip(self.stages, outputs, strict=True):
            self.reports.post(stage.index, output)
        self.head._poll_kv_transfer_progress()

    def _answer_lookups(self) -> None:
        lookup = self.sched._lookup_client
        deadline = time.monotonic() + 10.0
        while any(lookup.is_pending(sid) for sid in lookup.pending_ids()):
            assert time.monotonic() < deadline, "a prefetched lookup never answered"
            time.sleep(0.001)

    # -- requests --------------------------------------------------------------
    def serve(self, seq) -> None:
        self.engine.add(seq)
        for _ in range(100):
            if seq.status == SequenceStatus.FINISHED:
                return
            self.step()
        raise AssertionError("the request never finished")

    def settle(self) -> None:
        """Step until no demotion, load, state report or late report is left."""
        for _ in range(60):
            if (
                not self.connector.has_pending_work()
                and not self.bm.has_pending_state_store_pins()
                and self._late.is_empty()
            ):
                return
            self.step()
        raise AssertionError("the tier did not settle")

    def prefill(self, seq) -> None:
        """Admit `seq` and step until its whole prompt is computed."""
        self.engine.add(seq)
        for _ in range(100):
            if seq.status == SequenceStatus.RUNNING and (
                seq.num_cached_tokens >= seq.num_prompt_tokens
            ):
                return
            self.step()
        raise AssertionError("the prompt was never computed")

    # -- what the server holds ----------------------------------------------------
    def images_on_server(self, server, prefix_hash: int) -> list[bytes | None]:
        """Each stage's stored image of `prefix_hash`, None where it has none."""
        return [server.at().get(stage.state.key(prefix_hash)) for stage in self.stages]


def _seq(n_blocks, base=0, max_tokens=1, extra_tokens=(), **kwargs):
    return Sequence(
        [base + i for i in range(n_blocks * BLOCK)] + list(extra_tokens),
        BLOCK,
        sampling_params=SamplingParams(max_tokens=max_tokens),
        has_per_req_cache=True,
        **kwargs,
    )


def _next_turn(first, new_blocks=2):
    """`first`'s prompt again, followed by a new turn."""
    return Sequence(
        list(first.token_ids[: first.num_prompt_tokens])
        + list(range(50_000, 50_000 + new_blocks * BLOCK)),
        BLOCK,
        sampling_params=SamplingParams(max_tokens=2),
        has_per_req_cache=True,
    )


def _digests(seq) -> list[bytes]:
    hashes = prompt_chunk_hashes(seq, BLOCK)
    return [hashes[i : i + DIGEST_BYTES] for i in range(0, len(hashes), DIGEST_BYTES)]


def _assert_images(node, server, seq, anchor_tokens, prefix_hash) -> None:
    """Every stage's image of the anchor is on the server, of the stage's own
    size, holding what that stage's forward left at the anchor."""
    stored = node.images_on_server(server, prefix_hash)
    prefix = tuple(seq.token_ids[:anchor_tokens])
    for stage, data in zip(node.stages, stored, strict=True):
        assert data is not None, f"stage {stage.index} stored no image"
        assert len(data) == image_bytes(stage.index)
        assert data == stage.state_image(prefix).numpy().tobytes()


def _assert_rows(node, server, seq, chunks) -> None:
    """Every stage's MLA rows of `chunks` are on the server, each stage's
    object its own rows (the last stage's with the draft rows)."""
    digests = _digests(seq)
    for chunk in chunks:
        for stage in node.stages:
            stored = server.at()[node.kv_key(stage.index, digests[chunk])]
            assert len(stored) == stage.memory.bytes_per_block
            assert stored == stage.kv_image(_block_prefix(seq, chunk)).numpy().tobytes()


# --------------------------------------------------------------------- tests
def _sent_out_and_evicted(node, server):
    """`first` prefilled, its rows and anchor image stored, then evicted from
    HBM by a filler. Returns `first`, its anchor tokens and hash."""
    first = _seq(PROMPT)
    node.serve(first)
    node.settle()
    anchor_tokens, h = node.anchor(first)
    filler = _seq(PROMPT, base=100_000)
    node.serve(filler)
    node.settle()
    return first, anchor_tokens, h


@pytest.mark.parametrize("policy", ["eager"])
def test_a_k3_prompt_evicted_from_hbm_comes_back_with_its_state_on_every_stage(
    prefill_node, server, policy
):
    node = prefill_node(policy=policy)
    # Each stage's startup probes: one KV chunk and one image of its own size.
    assert len(server.at()) == 2 * PP
    first, anchor_tokens, h = _sent_out_and_evicted(node, server)
    assert anchor_tokens == (PROMPT - 1) * BLOCK  # the last block is recomputed
    # 2. Every stage's rows and anchor image left HBM for the server.
    _assert_images(node, server, first, anchor_tokens, h)
    _assert_rows(node, server, first, range(anchor_tokens // BLOCK))
    assert h in node.bm.state_offload.hashes
    # 3. The filler took the anchor's block, and its HBM image with it.
    assert not node.bm.paged_state_checkpoints.contains(h)
    boundaries = node.bm.state_tier_boundaries
    resumes = len(node.resumes)

    # 4. The prompt comes back with a new turn.
    again = _next_turn(first)
    node.prefill(again)
    assert node.bm.state_tier_boundaries == boundaries + 1
    (load,) = node.loads
    start, end = load.load_spec.hbm_cached_tokens, load.load_spec.lmcache_cached_tokens
    assert start < end == anchor_tokens
    assert [(rid, ph) for rid, ph, _slot in node.state_loads] == [(again.id, h)]
    # The forward resumed at the anchor on exactly its prefix's KV and state.
    assert node.resumes[resumes:][0] == (again.id, anchor_tokens, True, True)
    assert all(kv and state for _id, _lo, kv, state in node.resumes)
    stats = node.bm.state_offload.stats()
    assert (stats["loads_completed"], stats["loads_failed"]) == (1, 0)
    assert node.sched.get_statistics()["load_failures"] == 0
