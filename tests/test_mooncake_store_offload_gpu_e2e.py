# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""KV blocks through a real Mooncake Store and back, on a real GPU.

Skipped unless a ROCm or CUDA GPU, Triton and ``mooncake.store`` are present
and a running Store is named by

* ``ATOM_TEST_MOONCAKE_STORE_MASTER`` -- its master, ``host:port``;
* ``ATOM_TEST_MOONCAKE_STORE_METADATA`` -- its metadata server,
  ``http://host:port/metadata``;
* ``ATOM_TEST_MOONCAKE_STORE_RDMA_DEVICE`` (optional) -- an RDMA device to use
  instead of TCP; the test then sets ``MC_NUM_QP_PER_EP=1`` for itself;
* ``ATOM_TEST_MOONCAKE_STORE_LOCAL_HOSTNAME`` (optional) -- this host's
  reachable address, when ``ATOM_HOST_IP`` does not give it;
* the P/D tiers (optional, ``protocol`` ``hip``):
  ``ATOM_TEST_MOONCAKE_STORE_LOCAL_SEGMENT_GIB`` (the worker's own DRAM),
  ``ATOM_TEST_MOONCAKE_STORE_PAIRED_SEGMENTS`` (comma-separated HBM owners,
  all paired with this GPU), ``ATOM_TEST_MOONCAKE_STORE_SPILL_SEGMENTS``
  (comma-separated DRAM owners on another tray, through the device relay of
  ``ATOM_TEST_MOONCAKE_STORE_RELAY_MIB`` MiB, default 64). The master needs
  ``MC_MASTER_STRICT_PREFERRED_SEGMENTS=1``; every chunk must land on the
  first of those tiers, in that order, that has room, and nowhere else.

The worker is the real one -- dense or M3 PAGE codec, block GPU connector, a transfer
pool registered in HBM, the startup probe -- with only the TP group faked.
"""

from __future__ import annotations

import importlib.util
import os
import time
import uuid
from types import SimpleNamespace

import pytest
from aiter_stub import importable

torch = pytest.importorskip("torch")

from atom.config import KVCacheTensor
from atom.kv_transfer.disaggregation.types import (
    ConnectorCompletion,
    LoadOperationId,
    SaveOperationId,
    SaveSourceGroupId,
)
from atom.kv_transfer.offload.chunked_scheduler import (
    DENSE_PAGE_SOURCE_QUIESCENT_CHANNEL,
    DENSE_PAGE_SOURCE_SAFE_CHANNEL,
    DENSE_PAGE_STORE_CHANNEL,
)
from atom.kv_transfer.offload.hybrid.dsv4.codec import DSV4PageSlotCodec
from atom.kv_transfer.offload.kv_store import worker as store_worker_mod
from atom.kv_transfer.offload.metadata import (
    LMCacheOffloadMetadata,
    LMCacheReqMeta,
    LoadSpec,
    SaveSpec,
)
from atom.kv_transfer.offload.mooncake_store import keys
from atom.kv_transfer.offload.mooncake_store.worker import (
    MooncakeStoreOffloadConnector,
)

_MASTER = os.environ.get("ATOM_TEST_MOONCAKE_STORE_MASTER", "")
_METADATA = os.environ.get("ATOM_TEST_MOONCAKE_STORE_METADATA", "")
_RDMA_DEVICE = os.environ.get("ATOM_TEST_MOONCAKE_STORE_RDMA_DEVICE", "")
_LOCAL_HOSTNAME = os.environ.get("ATOM_TEST_MOONCAKE_STORE_LOCAL_HOSTNAME", "")


def _names(variable: str) -> list[str]:
    return [n.strip() for n in os.environ.get(variable, "").split(",") if n.strip()]


_LOCAL_SEGMENT_GIB = int(
    os.environ.get("ATOM_TEST_MOONCAKE_STORE_LOCAL_SEGMENT_GIB", "") or "0"
)
_PAIRED = _names("ATOM_TEST_MOONCAKE_STORE_PAIRED_SEGMENTS")
_SPILL = _names("ATOM_TEST_MOONCAKE_STORE_SPILL_SEGMENTS")
_RELAY_MIB = int(os.environ.get("ATOM_TEST_MOONCAKE_STORE_RELAY_MIB", "") or "64")
_TIERED = bool(_LOCAL_SEGMENT_GIB or _PAIRED or _SPILL)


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
    if (
        importlib.util.find_spec("mooncake") is None
        or importlib.util.find_spec("mooncake.store") is None
    ):
        return "mooncake.store is required"
    if not (_MASTER and _METADATA):
        return (
            "set ATOM_TEST_MOONCAKE_STORE_MASTER and "
            "ATOM_TEST_MOONCAKE_STORE_METADATA to a running Mooncake Store"
        )
    return ""


_SKIP_REASON = _skip_reason()
pytestmark = pytest.mark.skipif(bool(_SKIP_REASON), reason=_SKIP_REASON)

BLOCK = 16
CHUNK = 256
PROMPT = 4 * CHUNK
# Source blocks [0, 64), destination blocks [64, 128).
NUM_BLOCKS = 2 * PROMPT // BLOCK
SOURCE = list(range(PROMPT // BLOCK))
DESTINATION = list(range(PROMPT // BLOCK, NUM_BLOCKS))


def _config():
    extra = {
        "mooncake_store.master": _MASTER,
        "mooncake_store.metadata": _METADATA,
        "mooncake_store.protocol": "rdma" if _RDMA_DEVICE else "tcp",
        "mooncake_store.rdma_devices": _RDMA_DEVICE,
        "mooncake_store.chunk_tokens": CHUNK,
        "mooncake_store.save_pool_mib": 16,
        "mooncake_store.load_pool_mib": 16,
    }
    if _LOCAL_HOSTNAME:
        extra["mooncake_store.local_hostname"] = _LOCAL_HOSTNAME
    if _TIERED:
        extra["mooncake_store.protocol"] = "hip"
        extra["mooncake_store.rdma_devices"] = ""
        extra["mooncake_store.local_segment_gib"] = _LOCAL_SEGMENT_GIB
        if _PAIRED:
            extra["mooncake_store.paired_segments"] = [list(_PAIRED)]
        if _SPILL:
            extra["mooncake_store.spill_segments"] = list(_SPILL)
            extra["mooncake_store.relay_mib"] = _RELAY_MIB
    return SimpleNamespace(
        kv_transfer_config={
            "kv_connector": "mooncake_store",
            "kv_role": "offload",
            "kv_connector_extra_config": extra,
        },
        kv_cache_block_size=BLOCK,
        decode_context_parallel_size=1,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        hf_config=SimpleNamespace(num_hidden_layers=2, model_type="glm_moe_dsa"),
        # A fresh namespace per run: a key put by an earlier run "already
        # exists" and would keep that run's bytes.
        model=f"mooncake-store-e2e-{uuid.uuid4().hex}",
        kv_cache_dtype="fp8",
        speculative_config=None,
    )


def _kv_caches(device):
    """Two GLM-5.2-like layers: 576-byte MLA rows and 144-byte indexer rows."""
    return {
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


def _drain(worker, until, *, timeout_s=60.0):
    """Collect worker reports until ``until(collected)`` holds."""
    collected = {"saved": set(), "loaded": set(), "failed": set(), "completions": set()}
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        output = worker.get_finished()
        collected["saved"] |= output.finished_saving
        collected["loaded"] |= output.finished_loading
        collected["failed"] |= output.failed_loading
        collected["completions"] |= output.connector_completions
        if until(collected):
            return collected
        time.sleep(0.01)
    raise AssertionError(f"worker reports incomplete after {timeout_s}s: {collected}")


@pytest.mark.parametrize("layout", ["dense", "m3"])
def test_kv_round_trip_through_the_store(monkeypatch, layout):
    if _RDMA_DEVICE:
        monkeypatch.setenv("MC_NUM_QP_PER_EP", "1")
    monkeypatch.setattr(
        store_worker_mod,
        "_tp_group",
        lambda: SimpleNamespace(world_size=1, rank_in_group=0),
    )
    device = torch.device("cuda", torch.cuda.current_device())
    kv_caches = _kv_caches(device)
    if layout == "m3":
        # Include target, draft and replicated index bytes. Opaque PAGEs must
        # preserve every plane, regardless of their different widths.
        widths = {
            "k_cache": 2048,
            "v_cache": 2048,
            "k_scale": 64,
            "v_scale": 64,
            "index_cache": 144 * BLOCK,
        }
        kv_caches = {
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
    all_caches = kv_caches
    config = _config()
    transfer = None
    if layout == "m3":
        from atom.kv_transfer.disaggregation.page_region import page_region
        from atom.kv_transfer.disaggregation.types import KVTransferTensors

        config.hf_config.model_type = "minimax_m3"
        transfer = KVTransferTensors(
            pages=[
                page_region(
                    t.reshape(NUM_BLOCKS, -1), semantic_role=f"m3.{layer}.{field}"
                )
                for layer, cache in kv_caches.items()
                for field, t in vars(cache).items()
            ]
        )
        transfer.set_block_count(NUM_BLOCKS)
        # Real M3 KVCacheTensor exposes target/draft K/V/scales only; the
        # index cache is published separately in transfer_tensors.
        kv_caches = {
            layer: SimpleNamespace(
                **{
                    field: t
                    for field, t in vars(cache).items()
                    if field != "index_cache"
                }
            )
            for layer, cache in all_caches.items()
        }
    worker = MooncakeStoreOffloadConnector(config)
    stored_keys: list[str] = []
    try:
        # Includes the startup probe: one chunk through the Store into HBM.
        worker.register_kv_caches(
            kv_caches, transfer_tensors=transfer, num_blocks=NUM_BLOCKS
        )
        if layout == "m3":
            assert isinstance(worker._codec, DSV4PageSlotCodec)
        for cache in all_caches.values():
            for tensor in vars(cache).values():
                if isinstance(tensor, torch.Tensor) and tensor.numel():
                    tensor.reshape(NUM_BLOCKS, -1)[DESTINATION[0] :].zero_()
        torch.cuda.synchronize(device)

        tokens = torch.randint(0, 150_000, (PROMPT,)).tolist()
        hashes = keys.chunk_hash_chain(tokens, CHUNK)
        save = LMCacheReqMeta(
            req_id="e2e",
            token_ids=[],
            block_ids=SOURCE,
            save_spec=SaveSpec(skip_leading_tokens=0),
            save_operation=SaveOperationId("e2e", 0),
            chunk_hashes=hashes,
        )
        metadata = LMCacheOffloadMetadata()
        metadata.add_request(save)
        worker.start_load_kv(metadata)
        operation = save.save_operation
        source_safe = {
            ConnectorCompletion(
                DENSE_PAGE_SOURCE_SAFE_CHANNEL,
                SaveSourceGroupId(operation, ((i * CHUNK, (i + 1) * CHUNK),)),
                True,
            )
            for i in range(PROMPT // CHUNK)
        }
        saved = _drain(
            worker,
            lambda got: operation in got["saved"] and source_safe <= got["completions"],
        )
        assert ConnectorCompletion(DENSE_PAGE_STORE_CHANNEL, operation, True) in (
            saved["completions"]
        )
        assert (
            ConnectorCompletion(DENSE_PAGE_SOURCE_QUIESCENT_CHANNEL, operation, True)
            in saved["completions"]
        )
        stored_keys = keys.chunk_keys(
            worker._namespace, 0, 1, hashes, 0, PROMPT // CHUNK
        )
        assert worker._client.exists(stored_keys) == [1] * len(stored_keys)

        load = LMCacheReqMeta(
            req_id="e2e",
            token_ids=[],
            block_ids=DESTINATION,
            load_spec=LoadSpec(
                hbm_cached_tokens=0, lmcache_cached_tokens=PROMPT, can_load=True
            ),
            load_operation=LoadOperationId("e2e", 0),
            chunk_hashes=hashes,
        )
        metadata = LMCacheOffloadMetadata()
        metadata.add_request(load)
        worker.start_load_kv(metadata)
        loaded = _drain(
            worker,
            lambda got: got["loaded"] or got["failed"],
        )
        assert loaded["loaded"] == {load.load_operation}
        assert loaded["failed"] == set()

        torch.cuda.synchronize(device)
        for name, cache in all_caches.items():
            for field, tensor in vars(cache).items():
                if isinstance(tensor, torch.Tensor) and tensor.numel():
                    blocks = tensor.reshape(NUM_BLOCKS, -1)
                    assert torch.equal(
                        blocks[DESTINATION], blocks[SOURCE]
                    ), f"{name}.{field} differs after the Store round trip"
        assert worker._pool.quarantined("save") == 0
        assert worker._pool.quarantined("load") == 0
        if _TIERED:
            # Only on the segments the puts named, the first with room
            # first: never a segment reached over the NIC.
            tiers = worker._client.preferred_segments()
            desc = worker._client._store.batch_get_replica_desc(stored_keys)
            landed = [
                replica.get_memory_descriptor().buffer_descriptor.transport_endpoint
                for key in stored_keys
                for replica in desc[key]
            ]
            assert set(landed) <= set(tiers), f"chunks on {landed}, tiers {tiers}"
            assert landed[0] == tiers[0], f"chunks on {landed}, tiers {tiers}"
    finally:
        client = worker._client
        if client is not None:
            for key in stored_keys:
                client.remove(key, force=True)
        worker.close()
