# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Pipelined Store loads (``ATOM_STORE_LOAD_PIPELINE``) on real HIP streams.

The worker is the real one -- dense codec, block GPU connector, a transfer
pool in HBM, in-place unpacks on the forward stream -- with the Store faked:
a put keeps a slot's bytes in device memory, and a get writes them back into
a slot from a stream of its own, unordered with the forward stream, as the
Store's transport does. The forward stream is held busy while loads run, so a
load reported at enqueue (mode 2) is reported before its unpacks ran.

Skipped without a ROCm or CUDA GPU and Triton.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from aiter_stub import importable

torch = pytest.importorskip("torch")

from atom.config import KVCacheTensor
from atom.kv_transfer.disaggregation.types import LoadOperationId, SaveOperationId
from atom.kv_transfer.offload.kv_store import worker as store_worker_mod
from atom.kv_transfer.offload.metadata import LMCacheReqMeta, LoadSpec, SaveSpec
from atom.kv_transfer.offload.mooncake_store import keys
from atom.kv_transfer.offload.mooncake_store.worker import (
    MooncakeStoreOffloadConnector,
)


def _skip_reason() -> str:
    if not (
        hasattr(torch, "cuda")
        and torch.cuda.is_available()
        and (
            getattr(torch.version, "hip", None) or getattr(torch.version, "cuda", None)
        )
    ):
        return "a ROCm or CUDA GPU is required"
    if not importable("triton"):
        return "Triton is required for the dense staging kernels"
    return ""


_SKIP_REASON = _skip_reason()
pytestmark = pytest.mark.skipif(bool(_SKIP_REASON), reason=_SKIP_REASON)

BLOCK = 16
CHUNK = 256
BLOCKS_PER_CHUNK = CHUNK // BLOCK
# Request A has 4 chunks, B 12: B's gets need the slots A's unpacks used.
A_CHUNKS, B_CHUNKS = 4, 12
A_SOURCE = list(range(A_CHUNKS * BLOCKS_PER_CHUNK))
B_SOURCE = list(range(A_SOURCE[-1] + 1, A_SOURCE[-1] + 1 + B_CHUNKS * BLOCKS_PER_CHUNK))
A_DESTINATION = list(range(B_SOURCE[-1] + 1, B_SOURCE[-1] + 1 + len(A_SOURCE)))
B_DESTINATION = list(
    range(A_DESTINATION[-1] + 1, A_DESTINATION[-1] + 1 + len(B_SOURCE))
)
NUM_BLOCKS = B_DESTINATION[-1] + 1
LOAD_POOL_MIB = 3


def _config():
    return SimpleNamespace(
        kv_transfer_config={
            "kv_connector": "mooncake_store",
            "kv_role": "offload",
            "kv_connector_extra_config": {
                "mooncake_store.master": "127.0.0.1:1",
                "mooncake_store.metadata": "http://127.0.0.1:2/metadata",
                "mooncake_store.protocol": "tcp",
                "mooncake_store.local_hostname": "127.0.0.1",
                "mooncake_store.chunk_tokens": CHUNK,
                "mooncake_store.save_pool_mib": 4,
                "mooncake_store.load_pool_mib": LOAD_POOL_MIB,
            },
        },
        kv_cache_block_size=BLOCK,
        decode_context_parallel_size=1,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        hf_config=SimpleNamespace(num_hidden_layers=2, model_type="glm_moe_dsa"),
        model="kv-store-load-pipeline-gpu",
        kv_cache_dtype="fp8",
        speculative_config=None,
    )


class _FakeClient:
    """What the pool and the stats line ask of a Store client."""

    def register(self, ptr, nbytes):
        pass

    def unregister(self, ptr):
        pass

    def exists(self, names):
        return [0] * len(names)

    def stats(self):
        return {"counts": {}, "failures": {}}

    def close(self):
        pass


class _FakeStore:
    """A put keeps the slot's bytes; a get writes them back from a stream of
    its own, waited for by the host only, like the Store's transport."""

    def __init__(self, worker):
        self.worker = worker
        self.objects: dict[str, torch.Tensor] = {}
        self.stream = torch.cuda.Stream()
        # Slots a get wrote while a queued unpack still had to read them.
        self.overwritten: list[int] = []

    def put(self, client, req, run, names, slots):
        torch.cuda.synchronize()
        for name, slot in zip(names, slots):
            self.objects[name] = slot.tensor.clone()
        torch.cuda.synchronize()

    def settle_put(self, pool, slots, answer):
        pool.release(slots)

    def get(self, client, names, slots):
        for pending in self.worker._all_pending_unpacks:
            for queued, done, _owner in pending:
                ids = {slot.index for slot in queued}
                if not done.query():
                    self.overwritten += [s.index for s in slots if s.index in ids]
        with torch.cuda.stream(self.stream):
            for name, slot in zip(names, slots):
                slot.tensor.copy_(self.objects[name])
        self.stream.synchronize()


def _m3_caches(device):
    """MiniMax-M3-like PAGEs: target, draft and index planes per layer."""
    from atom.kv_transfer.disaggregation.page_region import page_region
    from atom.kv_transfer.disaggregation.types import KVTransferTensors

    widths = {
        "k_cache": 2048,
        "v_cache": 2048,
        "k_scale": 64,
        "v_scale": 64,
        "index_cache": 144 * BLOCK,
    }
    caches = {
        name: SimpleNamespace(
            **{
                field: torch.randint(
                    0, 256, (NUM_BLOCKS, width), dtype=torch.uint8, device=device
                )
                for field, width in widths.items()
                if name != "draft" or field != "index_cache"
            }
        )
        for name in ("dense", "sparse", "draft")
    }
    transfer = KVTransferTensors(
        pages=[
            page_region(t.reshape(NUM_BLOCKS, -1), semantic_role=f"m3.{layer}.{field}")
            for layer, cache in caches.items()
            for field, t in vars(cache).items()
        ]
    )
    transfer.set_block_count(NUM_BLOCKS)
    # The index cache is published in the transfer tensors only.
    kv_caches = {
        layer: SimpleNamespace(
            **{f: t for f, t in vars(cache).items() if f != "index_cache"}
        )
        for layer, cache in caches.items()
    }
    rows = [t for cache in caches.values() for t in vars(cache).values()]
    return kv_caches, transfer, rows


def _dense_caches(device):
    """Two GLM-5.2-like layers: 576-byte MLA rows and 144-byte indexer rows."""
    kv_caches = {
        f"layer_{layer}": KVCacheTensor(
            layer_num=layer,
            k_cache=torch.randint(
                0, 256, (NUM_BLOCKS * BLOCK, 1, 576), dtype=torch.uint8, device=device
            ),
            index_cache=torch.randint(
                0, 256, (NUM_BLOCKS, BLOCK, 144), dtype=torch.uint8, device=device
            ),
        )
        for layer in range(2)
    }
    rows = [
        t for cache in kv_caches.values() for t in (cache.k_cache, cache.index_cache)
    ]
    return kv_caches, None, rows


def _save(worker, req_id, source, hashes):
    worker._do_save_req(
        LMCacheReqMeta(
            req_id=req_id,
            token_ids=[],
            block_ids=source,
            save_spec=SaveSpec(skip_leading_tokens=0),
            save_operation=SaveOperationId(req_id, 0),
            chunk_hashes=hashes,
        )
    )


def _load(req_id, destination, hashes):
    return LMCacheReqMeta(
        req_id=req_id,
        token_ids=[],
        block_ids=destination,
        load_spec=LoadSpec(
            hbm_cached_tokens=0,
            lmcache_cached_tokens=len(destination) * BLOCK,
            can_load=True,
        ),
        load_operation=LoadOperationId(req_id, 0),
        chunk_hashes=hashes,
    )


@pytest.mark.parametrize("layout", ["m3", "dense"])
@pytest.mark.parametrize("mode", [1, 2])
def test_queued_unpacks_land_before_readers_and_before_slot_reuse(
    monkeypatch, mode, layout
):
    monkeypatch.setenv("ATOM_STORE_LOAD_PIPELINE", str(mode))
    monkeypatch.setattr(
        store_worker_mod,
        "_tp_group",
        lambda: SimpleNamespace(world_size=1, rank_in_group=0),
    )
    device = torch.device("cuda", torch.cuda.current_device())
    forward = torch.cuda.Stream(device=device)
    config = _config()
    if layout == "m3":
        config.hf_config.model_type = "minimax_m3"
        kv_caches, transfer, caches = _m3_caches(device)
    else:
        kv_caches, transfer, caches = _dense_caches(device)
    blocks = [t.reshape(NUM_BLOCKS, -1) for t in caches]
    worker = MooncakeStoreOffloadConnector(config)
    store = _FakeStore(worker)
    monkeypatch.setattr(worker, "_open_client", lambda endpoint: _FakeClient())
    monkeypatch.setattr(worker, "_probe_store", lambda *args: None)
    monkeypatch.setattr(worker, "_store_marked", lambda *args: False)
    monkeypatch.setattr(worker, "_load_refusal", lambda client: None)
    monkeypatch.setattr(worker, "_put_chunks", store.put)
    monkeypatch.setattr(worker, "_settle_put", store.settle_put)
    monkeypatch.setattr(worker, "_get_chunks", store.get)
    monkeypatch.setattr(worker, "_get_failure", lambda pool, slots, answer: None)
    try:
        with torch.cuda.stream(forward):  # registration takes the forward stream
            worker.register_kv_caches(
                kv_caches, transfer_tensors=transfer, num_blocks=NUM_BLOCKS
            )
        assert worker._in_place
        pool = worker._pool
        window = pool.window("load", 1)
        a_windows = -(-A_CHUNKS // window)
        # A's windows all queue; B needs more slots than the region has left.
        assert worker._queued_unpack_limit(pool) + 1 >= a_windows
        assert A_CHUNKS + B_CHUNKS > pool.usable("load")
        tokens = torch.randint(0, 150_000, ((A_CHUNKS + B_CHUNKS) * CHUNK,)).tolist()
        a_hashes = keys.chunk_hash_chain(tokens[: A_CHUNKS * CHUNK], CHUNK)
        b_hashes = keys.chunk_hash_chain(tokens[A_CHUNKS * CHUNK :], CHUNK)
        _save(worker, "a", A_SOURCE, a_hashes)
        _save(worker, "b", B_SOURCE, b_hashes)
        # One load first, so no kernel compiles while the stream is held.
        warm = _load("a", A_DESTINATION, a_hashes)
        warm.load_operation = LoadOperationId("a", 1)
        worker._do_load_req(warm)
        worker.get_finished()
        for rows in blocks:
            rows[A_DESTINATION[0] :].zero_()
        torch.cuda.synchronize(device)

        # The forward stream is busy for a while: every unpack queues behind it.
        with torch.cuda.stream(forward):
            torch.cuda._sleep(2_000_000_000)
        a = _load("a", A_DESTINATION, a_hashes)
        worker._do_load_req(a)
        assert worker.get_finished().finished_loading == {a.load_operation}
        queued = [done for _slots, done, _owner in worker._pending_unpacks()]
        if mode == 1:  # reported once the device ran them
            assert queued == []
        elif layout == "m3":  # reported at enqueue: before the device ran them
            assert len(queued) == a_windows
            assert not any(done.query() for done in queued)
        # The dense codec's block-id upload is a blocking copy on the forward
        # stream: its unpacks are queued only once the stream has drained, so
        # only the ordering below is checked for it.
        # B's gets need A's slots back: they wait for A's unpacks.
        b = _load("b", B_DESTINATION, b_hashes)
        worker._do_load_req(b)
        assert worker.get_finished().finished_loading == {b.load_operation}
        assert store.overwritten == []

        # A reader on the forward stream sees every loaded byte.
        with torch.cuda.stream(forward):
            read = [
                (rows[A_DESTINATION].clone(), rows[B_DESTINATION].clone())
                for rows in blocks
            ]
        forward.synchronize()
        for rows, (a_read, b_read) in zip(blocks, read):
            assert torch.equal(a_read, rows[A_SOURCE])
            assert torch.equal(b_read, rows[B_SOURCE])
        assert pool.quarantined("load") == 0
    finally:
        worker.close()
