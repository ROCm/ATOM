# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""The native Mooncake Store offload connector (``mooncake_store``), on CPU.

Mooncake is faked by a ``MooncakeDistributedStore`` stand-in that moves bytes
by address (ctypes) between registered host buffers and one dict per master,
so puts and gets are zero-copy here as they are on the NIC. The block GPU
connector is faked by one that packs a byte pattern per KV block. sysfs is a
temporary tree shaped like a rail-optimized MI355X node (pit2-p03-g40), where
HIP numbers the GPUs in KFD order, not PCI order.
"""

from __future__ import annotations

import array
import copy
import ctypes
import json
import logging
import math
import shutil
import sys
import threading
import time
import types
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import zmq
from conftest import MockConfig, with_min_load

from atom.config import KVCacheTensor
from atom.distributed.pp_transport import PPStageTransport
from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.kv_transfer.disaggregation.pp_kv_aggregator import PPKVAggregator
from atom.kv_transfer.disaggregation.types import (
    ConnectorCompletion,
    KVConnectorOutput,
    LoadOperationId,
    SaveOperationId,
    SaveSourceGroupId,
)
from atom.kv_transfer.offload import _offload_common as offload_common_mod
from atom.kv_transfer.offload import chunked_scheduler as chunked_scheduler_mod
from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload._block_gpu_connector import BlockGPUConnector
from atom.kv_transfer.offload.chunked_scheduler import (
    DENSE_PAGE_SOURCE_QUIESCENT_CHANNEL,
    DENSE_PAGE_SOURCE_SAFE_CHANNEL,
    DENSE_PAGE_STORE_CHANNEL,
)
from atom.kv_transfer.offload.dense.connector import (
    DenseOffloadConnector,
    DenseOffloadScheduler,
)
from atom.kv_transfer.offload.dense.kv_byte_codec import DenseKVByteCodec
from atom.kv_transfer.offload.kv_store import pool as pool_mod
from atom.kv_transfer.offload.kv_store import scheduler as store_scheduler_mod
from atom.kv_transfer.offload.kv_store import worker as store_worker_mod
from atom.kv_transfer.offload.metadata import (
    LMCacheOffloadMetadata,
    LMCacheReqMeta,
    LoadSpec,
    SaveSpec,
)
from atom.kv_transfer.offload.mooncake_store import async_lookup as async_lookup_mod
from atom.kv_transfer.offload.mooncake_store import client as store_client
from atom.kv_transfer.offload.mooncake_store import keys, nic
from atom.kv_transfer.offload.mooncake_store import scheduler as scheduler_mod
from atom.kv_transfer.offload.mooncake_store import taint as taint_mod
from atom.kv_transfer.offload.mooncake_store import worker as worker_mod
from atom.kv_transfer.offload.mooncake_store.config import (
    StorePool,
    check_engine_compatibility,
    parse_mooncake_store_config,
)
from atom.kv_transfer.offload.mooncake_store.layouts import mooncake_codec_id
from atom.kv_transfer.offload.mooncake_store.pool import (
    SlotPoolExhausted,
    TransferSlotPool,
)
from atom.kv_transfer.offload.mooncake_store.scheduler import (
    MooncakeStoreOffloadScheduler,
    prompt_chunk_hashes,
)
from atom.kv_transfer.offload.mooncake_store.worker import (
    MooncakeStoreOffloadConnector,
)
from atom.metrics.pp_stage import PPLoopMetrics
from atom.model_engine.arg_utils import (
    compose_kv_offload_config,
    kv_offload_connector_config,
)
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence, SequenceStatus
from atom.sampling_params import SamplingParams

MASTER = "10.0.0.1:26051"
METADATA = "http://10.0.0.1:26080/metadata"
BLOCK = 4  # tokens per KV block
CHUNK = 8  # tokens per Store chunk: two blocks
BYTES_PER_BLOCK = 16
CHUNK_BYTES = BYTES_PER_BLOCK * CHUNK // BLOCK
SLOT = 4096  # one slot's stride for CHUNK_BYTES
NAMESPACE = "atomkv1-test"


# --- fakes -------------------------------------------------------------------


class FakeCluster:
    """The masters a test's Store clients reach, each holding its objects."""

    def __init__(self) -> None:
        self.objects: dict[str, dict[str, bytes]] = {}
        # Per master: the Mooncake group each grouped key was put in.
        self.groups: dict[str, dict[str, str]] = {}
        # Per master: the ReplicateConfig each put-session object was made with.
        self.markers: dict[str, dict[str, object]] = {}
        self.stores: list[FakeStore] = []
        self.setup_rc = 0
        # Per master: a setup result other than `setup_rc`.
        self.setup_rc_of: dict[str, int] = {}
        # A get that reports success but never writes: the probe must notice.
        self.silent_gets = False
        # The result of every put not in a store's put_codes, if set.
        self.put_code: int | None = None
        # A call every store raises from, as `FakeStore.raise_on`.
        self.raise_on: str | None = None
        # Lookup results every store answers, as `FakeStore.exist_codes`.
        self.exist_codes: dict[str, int] = {}

    def new_store(self) -> FakeStore:
        store = FakeStore(self)
        self.stores.append(store)
        return store

    def store_of(self, master: str) -> FakeStore:
        return next(
            s for s in self.stores if s.setup_args and s.setup_args[6] == master
        )


class FakeStore:
    """``MooncakeDistributedStore`` over host memory, zero-copy by address."""

    def __init__(self, cluster: FakeCluster) -> None:
        self.cluster = cluster
        self.objects: dict[str, bytes] = {}
        self.groups: dict[str, str] = {}
        # Each put's group ids; None for a put without a ReplicateConfig.
        self.put_group_ids: list[list[str] | None] = []
        self.setup_args: tuple | None = None
        self.registered: dict[int, int] = {}
        self.calls: list[tuple] = []
        self.put_codes: dict[str, int] = {}
        self.get_codes: dict[str, int] = {}
        self.exist_codes: dict[str, int] = {}
        # Put sessions this client started: key -> (size, config).
        self.sessions: dict[str, tuple] = {}
        self.session_codes: dict[str, int] = {}
        self.register_rc = 0
        self.raise_on: str | None = None
        self.closed = False

    def setup(self, *args):
        self.setup_args = args
        rc = self.cluster.setup_rc_of.get(args[6], self.cluster.setup_rc)
        if rc:
            return rc
        self.objects = self.cluster.objects.setdefault(args[6], {})
        self.groups = self.cluster.groups.setdefault(args[6], {})
        self.markers = self.cluster.markers.setdefault(args[6], {})
        return 0

    def register_buffer(self, ptr, size):
        self.calls.append(("register", ptr, size))
        if self.register_rc:
            return self.register_rc
        self.registered[ptr] = size
        return 0

    def unregister_buffer(self, ptr):
        self.calls.append(("unregister", ptr))
        return 0 if self.registered.pop(ptr, None) is not None else -600

    def _is_registered(self, ptr, size):
        return any(
            base <= ptr and ptr + size <= base + n
            for base, n in self.registered.items()
        )

    def _maybe_raise(self, call):
        if call in (self.raise_on, self.cluster.raise_on):
            raise RuntimeError(f"{call} blew up")

    def batch_is_exist(self, keys):
        self.calls.append(("exists", list(keys)))
        self._maybe_raise("exists")
        return [
            self.exist_codes.get(
                k, self.cluster.exist_codes.get(k, int(k in self.objects))
            )
            for k in keys
        ]

    def batch_put_from(self, keys, ptrs, sizes, config=None):
        self.calls.append(("put", list(keys)))
        group_ids = None if config is None else list(config.group_ids)
        self.put_group_ids.append(group_ids)
        self._maybe_raise("put")
        if group_ids is not None and len(group_ids) != len(keys):
            return [store_client.INVALID_PARAMS] * len(keys)
        codes = []
        for index, (key, ptr, size) in enumerate(zip(keys, ptrs, sizes, strict=True)):
            code = self.put_codes.get(key, self.cluster.put_code)
            if code is None:
                if not self._is_registered(ptr, size):
                    code = store_client.TRANSFER_FAIL
                else:
                    # An existing key is a success and keeps its bytes and group.
                    if key not in self.objects:
                        self.objects[key] = ctypes.string_at(ptr, size)
                        if group_ids and group_ids[index]:
                            self.groups[key] = group_ids[index]
                    code = 0
            codes.append(code)
        return codes

    def batch_get_into(self, keys, ptrs, sizes):
        self.calls.append(("get", list(keys)))
        self._maybe_raise("get")
        codes = []
        for key, ptr, size in zip(keys, ptrs, sizes, strict=True):
            code = self.get_codes.get(key)
            if code is None:
                data = self.objects.get(key)
                if data is None:
                    code = store_client.OBJECT_NOT_FOUND
                elif len(data) > size:
                    code = store_client.INVALID_PARAMS
                elif not self._is_registered(ptr, len(data)):
                    code = store_client.TRANSFER_FAIL
                else:
                    if not self.cluster.silent_gets:
                        ctypes.memmove(ptr, data, len(data))
                    code = len(data)
            codes.append(code)
        return codes

    def batch_put_session_start(self, keys, sizes, config=None):
        self.calls.append(("session_start", list(keys)))
        self._maybe_raise("session_start")
        codes = []
        for key, size in zip(keys, sizes, strict=True):
            code = self.session_codes.get(key)
            if code is None:
                if key in self.sessions:
                    code = store_client.INVALID_PARAMS
                elif key in self.objects:
                    code = store_client.OBJECT_ALREADY_EXISTS
                else:
                    self.sessions[key] = (size, config)
                    code = 0
            codes.append(code)
        return codes

    def batch_put_session_end(self, keys):
        # The object is committed as the master reserved it: nothing written.
        self.calls.append(("session_end", list(keys)))
        codes = []
        for key in keys:
            if key not in self.sessions:
                codes.append(store_client.INVALID_PARAMS)
                continue
            size, config = self.sessions.pop(key)
            self.objects[key] = bytes(size)
            self.markers[key] = config
            codes.append(0)
        return codes

    def batch_put_session_revoke(self, keys):
        self.calls.append(("session_revoke", list(keys)))
        return [
            (
                0
                if self.sessions.pop(key, None) is not None
                else store_client.INVALID_PARAMS
            )
            for key in keys
        ]

    def remove(self, key, force=False):
        self.calls.append(("remove", key, force))
        return 0 if self.objects.pop(key, None) is not None else -704

    def close(self):
        self.closed = True
        self._maybe_raise("close")
        return 0


class FakeGPUConnector:
    """Packs each KV block as a byte pattern, as the block GPU connector would.

    ``kv`` is the GPU KV as block id -> bytes; a block never written holds a
    pattern derived from its id. A save packs tail-to-head and publishes one
    source-safe group per chunk inside ``track_save_source``, as the real
    connector does once a group's copy has fenced.
    """

    gpu_staging_chunk_bytes = CHUNK_BYTES
    gpu_staging_buffer_bytes = 4 * CHUNK_BYTES
    # The real token range -> KV block mapping, which in-place copies use.
    block_size = BLOCK
    _ranges_to_block_ids = BlockGPUConnector._ranges_to_block_ids
    _range_block_ids = BlockGPUConnector._range_block_ids

    def __init__(self, source_safe=None) -> None:
        self.kv: dict[int, bytes] = {}
        self.calls: list[tuple] = []
        self.source_safe = source_safe
        self.fail_from = False
        self.fail_to = False
        self.events: list = []
        self.closed = False
        self._operation = None

    @contextmanager
    def track_save_source(self, operation):
        previous, self._operation = self._operation, operation
        try:
            yield
        finally:
            self._operation = previous

    @staticmethod
    def pattern(block: int) -> bytes:
        return bytes((block * 7 + i) % 251 for i in range(BYTES_PER_BLOCK))

    def batched_from_gpu(self, slots, starts, ends, *, block_ids, producer_event=None):
        self.calls.append(("from", list(starts)))
        self.events.append(producer_event)
        if self.fail_from:
            raise RuntimeError("pack failed")
        for slot, start, end in sorted(
            zip(slots, starts, ends, strict=True), key=lambda item: -item[1]
        ):
            blocks = block_ids[start // BLOCK : end // BLOCK]
            data = b"".join(self.kv.get(b, self.pattern(b)) for b in blocks)
            slot.tensor.copy_(torch.frombuffer(bytearray(data), dtype=torch.uint8))
            if self._operation is not None and self.source_safe is not None:
                self.source_safe(SaveSourceGroupId(self._operation, ((start, end),)))

    def batched_to_gpu(self, slots, starts, ends, *, block_ids):
        self.calls.append(("to", list(starts)))
        if self.fail_to:
            raise RuntimeError("unpack failed")
        for slot, start, end in zip(slots, starts, ends, strict=True):
            data = slot.tensor.numpy().tobytes()
            for i, block in enumerate(block_ids[start // BLOCK : end // BLOCK]):
                self.kv[block] = data[i * BYTES_PER_BLOCK : (i + 1) * BYTES_PER_BLOCK]

    def close(self):
        self.closed = True


_AITER_FP8 = {"gfx942": torch.float8_e4m3fnuz, "gfx950": torch.float8_e4m3fn}


class _FakeAiterDtypes:
    """``aiter.dtypes`` as the arch in ``state`` resolves it."""

    def __init__(self, state) -> None:
        self._state = state

    @property
    def d_dtypes(self):
        return {"fp8": _AITER_FP8[self._state.gfx], "bf16": torch.bfloat16}


# Saves whose expected result is the serial path's own: the pipeline packs the
# next window while a put is in flight, a GPU copy failure there drains and
# claims after a fence, and it needs one save thread. Their pipelined
# counterparts are in test_kv_store_save_pipeline.py.
_SERIAL_SAVE_ONLY = {
    "test_put_failure_is_quiescent_and_reports_every_chunk",
    "test_gpu_copy_failure_claims_nothing",
    "test_the_kv_budget_holds_back_a_staging_buffer_per_copy_thread",
}


@pytest.fixture(autouse=True, params=["serial", "pipelined"])
def save_mode(request, monkeypatch):
    """Every test once per save path (``ATOM_STORE_SAVE_BATCH_CHUNKS`` 0 / 64)."""
    if request.param == "serial":
        monkeypatch.delenv("ATOM_STORE_SAVE_BATCH_CHUNKS", raising=False)
    elif request.node.originalname in _SERIAL_SAVE_ONLY:
        pytest.skip("the serial save's contract")
    else:
        monkeypatch.setenv("ATOM_STORE_SAVE_BATCH_CHUNKS", "64")
    return request.param


@pytest.fixture(autouse=True)
def aiter_arch(monkeypatch):
    """AITER's dtype table and arch detection, as on gfx950 to start.

    The namespace asks AITER what ``fp8`` is stored as; CPU runners have no
    AITER. Setting ``aiter_arch.gfx = "gfx942"`` makes it an MI300X.
    """
    state = SimpleNamespace(gfx="gfx950")
    package = types.ModuleType("aiter")
    package.dtypes = _FakeAiterDtypes(state)
    chip_info = types.ModuleType("aiter.jit.utils.chip_info")
    chip_info.get_gfx = lambda: state.gfx
    for name, module in (
        ("aiter", package),
        ("aiter.jit", types.ModuleType("aiter.jit")),
        ("aiter.jit.utils", types.ModuleType("aiter.jit.utils")),
        ("aiter.jit.utils.chip_info", chip_info),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return state


@pytest.fixture
def cluster(monkeypatch):
    # The flag is opt-in: every test here runs the default synchronous renewal
    # unless it sets ATOM_STORE_ASYNC_RENEW itself.
    monkeypatch.delenv("ATOM_STORE_ASYNC_RENEW", raising=False)
    # Loads run their windows serially unless a test opts in.
    monkeypatch.delenv("ATOM_STORE_LOAD_PIPELINE", raising=False)
    cluster = FakeCluster()
    monkeypatch.setattr(store_client, "_new_distributed_store", cluster.new_store)
    monkeypatch.setattr(
        store_client,
        "_new_replicate_config",
        lambda group_ids: SimpleNamespace(group_ids=list(group_ids)),
    )
    monkeypatch.setattr(
        store_client,
        "_new_marker_config",
        lambda replicas: SimpleNamespace(replica_num=replicas, with_hard_pin=True),
    )
    # What closed pools kept for the life of the process, per test.
    monkeypatch.setattr(pool_mod, "_UNSETTLED_ALLOCATIONS", [])
    return cluster


def _extra(**overrides):
    extra = {
        "mooncake_store.master": MASTER,
        "mooncake_store.metadata": METADATA,
        "mooncake_store.local_hostname": "10.0.0.2",
        "mooncake_store.protocol": "tcp",
        "mooncake_store.chunk_tokens": CHUNK,
    }
    for name, value in overrides.items():
        if value is None:
            extra.pop(f"mooncake_store.{name}", None)
        else:
            extra[f"mooncake_store.{name}"] = value
    return extra


def _config(role="offload", *, pp=1, tp=1, layers=4, extra=None, **fields):
    config = with_min_load(
        SimpleNamespace(
            kv_transfer_config={
                "kv_connector": "mooncake_store",
                "kv_role": role,
                "kv_connector_extra_config": _extra() if extra is None else extra,
            },
            kv_cache_block_size=BLOCK,
            decode_context_parallel_size=1,
            tensor_parallel_size=tp,
            pipeline_parallel_size=pp,
            hf_config=SimpleNamespace(
                num_hidden_layers=layers, model_type="glm_moe_dsa"
            ),
            model="test-model",
            kv_cache_dtype="fp8",
            speculative_config=None,
            # As `Config` holds it where no engine served a doorbell.
            kv_progress_doorbell_addr=None,
        )
    )
    for name, value in fields.items():
        setattr(config, name, value)
    return config


def _seq(req_id, num_prompt_tokens, *, offset=0, cached=0, **fields):
    seq = SimpleNamespace(
        id=req_id,
        token_ids=array.array("i", range(offset, offset + num_prompt_tokens)),
        num_prompt_tokens=num_prompt_tokens,
        num_cached_tokens=cached,
        block_table=list(range(-(-num_prompt_tokens // BLOCK))),
        offload_loaded=False,
        offload_load_failed=False,
    )
    for name, value in fields.items():
        setattr(seq, name, value)
    return seq


def _hashes(num_tokens, offset=0):
    return keys.chunk_hash_chain(list(range(offset, offset + num_tokens)), CHUNK)


def _key(hashes, index, *, rank=0, world=1, namespace=NAMESPACE):
    [key] = keys.chunk_keys(namespace, rank, world, hashes, index, index + 1)
    return key


def _save_req(req_id, num_tokens, *, skip=0, generation=0, offset=0, block_ids=None):
    return LMCacheReqMeta(
        req_id=req_id,
        token_ids=[],
        block_ids=(
            list(range(num_tokens // BLOCK)) if block_ids is None else block_ids
        ),
        save_spec=SaveSpec(skip_leading_tokens=skip),
        save_operation=SaveOperationId(req_id, generation),
        chunk_hashes=_hashes(num_tokens, offset),
    )


def _load_req(req_id, *, hbm, lmc, block_ids, end=None, generation=0, num_tokens=None):
    return LMCacheReqMeta(
        req_id=req_id,
        token_ids=[],
        block_ids=block_ids,
        load_spec=LoadSpec(
            hbm_cached_tokens=hbm,
            lmcache_cached_tokens=lmc,
            can_load=True,
            transfer_end_tokens=end,
        ),
        load_operation=LoadOperationId(req_id, generation),
        chunk_hashes=_hashes(num_tokens or (end or lmc)),
    )


def _store(operation, succeeded=True):
    return ConnectorCompletion(DENSE_PAGE_STORE_CHANNEL, operation, succeeded)


def _quiescent(operation):
    return ConnectorCompletion(DENSE_PAGE_SOURCE_QUIESCENT_CHANNEL, operation, True)


def _safe(operation, index):
    return ConnectorCompletion(
        DENSE_PAGE_SOURCE_SAFE_CHANNEL,
        SaveSourceGroupId(operation, ((index * CHUNK, (index + 1) * CHUNK),)),
        True,
    )


@pytest.fixture
def make_worker(cluster):
    """A worker whose GPU connector, pool and Store client are the fakes."""
    built = []

    def build(
        *, rank=0, world=1, save_slots=16, load_slots=16, config=None, namespace=None
    ):
        worker = MooncakeStoreOffloadConnector(config or _config())
        gpu = FakeGPUConnector(worker._source_group_safe)
        client = store_client.MooncakeStoreClient(
            local_hostname="10.0.0.2",
            metadata_server=METADATA,
            master_server_addr=MASTER,
            protocol="tcp",
            rdma_devices="",
        )
        pool = TransferSlotPool(
            device="cpu",
            chunk_bytes=CHUNK_BYTES,
            save_bytes=save_slots * SLOT,
            load_bytes=load_slots * SLOT,
            client=client,
        )
        worker._gpu_connector, worker._client, worker._pool = gpu, client, pool
        worker._taint_marker = taint_mod.TaintMarker(client)
        worker._namespace = namespace or NAMESPACE
        worker._rank, worker._world = rank, world
        worker._chunk_bytes = CHUNK_BYTES
        built.append(worker)
        return worker, gpu

    yield build
    for worker in built:
        worker.close()


@pytest.fixture
def slow_calls(monkeypatch):
    """Every Store call takes as long as Mooncake's batch wait."""
    monkeypatch.setattr(
        store_client.CallClock, "seconds", lambda _self: store_client.BATCH_WAIT_S
    )


@pytest.fixture
def scheduler_clock(monkeypatch):
    """The scheduler module's monotonic clock, advanced by hand.

    It starts at the real clock's reading, floored to a whole second: the
    workers compare a save's dispatch stamp with their own
    ``time.monotonic()``, and a whole-second start keeps the tests' sums of
    whole steps exact. Started at the raw reading (622.33...), ten steps of
    30.0 could land at 299.99999999999994 since the stamp, short of a
    300 s timeout, so a test failed for about one start in five.
    """
    clock = SimpleNamespace(now=float(math.floor(time.monotonic())))
    for module in (scheduler_mod, store_scheduler_mod):
        monkeypatch.setattr(
            module,
            "time",
            SimpleNamespace(
                monotonic=lambda: clock.now, perf_counter=time.perf_counter
            ),
        )
    return clock


# --- config ------------------------------------------------------------------


def test_config_defaults_and_shared_master():
    cfg = parse_mooncake_store_config(
        {
            "kv_connector_extra_config": {
                "mooncake_store.master": MASTER,
                "mooncake_store.metadata": METADATA,
                "mooncake_store.local_hostname": "10.0.0.2",
                "lmcache.chunk_size": 256,  # another backend's key: ignored
                "max_pending_saves": 4,
            }
        }
    )
    assert (cfg.master, cfg.metadata, dict(cfg.pools)) == (MASTER, METADATA, {})
    assert cfg.protocol == "rdma" and cfg.chunk_tokens == 256
    assert (cfg.load_pool_bytes, cfg.save_pool_bytes) == (1024 << 20, 256 << 20)
    assert cfg.save_abandon_timeout_s == 300.0
    assert cfg.owner_rdma_devices == cfg.rdma_devices == ()
    assert cfg.store_masters() == [StorePool(MASTER, METADATA)]
    assert cfg.pool_of("rdma3") == StorePool(MASTER, METADATA)


def test_config_falls_back_to_the_top_level_dict_and_resolves_the_host(monkeypatch):
    monkeypatch.setenv("ATOM_HOST_IP", "10.9.9.9")
    cfg = parse_mooncake_store_config(
        {
            "kv_connector": "mooncake_store",
            "mooncake_store.master": MASTER,
            "mooncake_store.metadata": "P2PHANDSHAKE",
            "mooncake_store.owner_rdma_devices": "rdma4, rdma5,",
        }
    )
    assert cfg.local_hostname == "10.9.9.9"
    assert cfg.metadata == "P2PHANDSHAKE"
    assert cfg.owner_rdma_devices == ("rdma4", "rdma5")


def test_config_per_nic_pools():
    pools = {
        "rdma0": {"master": "10.0.0.1:26051", "metadata": METADATA},
        "rdma1": {"master": "10.0.0.1:26151", "metadata": METADATA},
        "rdma2": {"master": "10.0.0.1:26051", "metadata": METADATA},
    }
    cfg = parse_mooncake_store_config(
        _extra(master=None, metadata=None, protocol="rdma", pools=pools)
    )
    assert cfg.master is None and cfg.pools["rdma1"].master == "10.0.0.1:26151"
    # A worker uses its NIC's pool; a NIC without one is refused.
    assert cfg.pool_of("rdma1") == StorePool("10.0.0.1:26151", METADATA)
    with pytest.raises(ValueError, match="no pool for RDMA device 'rdma3'"):
        cfg.pool_of("rdma3")
    # Two NICs naming one master make one lookup target.
    assert cfg.store_masters() == [
        StorePool("10.0.0.1:26051", METADATA),
        StorePool("10.0.0.1:26151", METADATA),
    ]


@pytest.mark.parametrize(
    "launcher_json",
    [
        # What the atomesh launcher sets as ATOM_KV_OFFLOAD_EXTRA_CONFIG: one
        # shared master ...
        (
            '{"mooncake_store.local_hostname":"10.1.1.1","mooncake_store.protocol":'
            '"rdma","mooncake_store.master":"10.1.1.1:26051","mooncake_store.'
            'metadata":"http://10.1.1.1:26080/metadata","mooncake_store.'
            'owner_rdma_devices":"rdma4,rdma5,rdma6,rdma7"}'
        ),
        # ... or one master per NIC.
        (
            '{"mooncake_store.local_hostname":"10.1.1.1","mooncake_store.protocol":'
            '"rdma","mooncake_store.pools":{"rdma0":{"master":"10.1.1.1:26051",'
            '"metadata":"http://10.1.1.1:26080/metadata"},"rdma1":{"master":'
            '"10.1.1.1:26151","metadata":"http://10.1.1.1:26180/metadata"}}}'
        ),
    ],
)
def test_config_takes_the_launcher_worker_config(launcher_json):
    offload = kv_offload_connector_config("mooncake_store", launcher_json)
    cfg = parse_mooncake_store_config(offload)
    assert cfg.protocol == "rdma" and cfg.local_hostname == "10.1.1.1"
    assert len(cfg.store_masters()) in (1, 2)
    assert cfg.pools or cfg.owner_rdma_devices == ("rdma4", "rdma5", "rdma6", "rdma7")


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"masterr": MASTER}, "unknown Mooncake Store offload setting"),
        ({"master": None}, "needs mooncake_store.master"),
        ({"pools": {"rdma0": {"master": MASTER, "metadata": METADATA}}}, "not both"),
        ({"master": "10.0.0.1"}, "host:port"),
        ({"master": "10.0.0.1:0"}, "host:port"),
        ({"metadata": ""}, "non-empty string"),
        ({"protocol": "ib"}, "protocol must be one of"),
        ({"chunk_tokens": 256.0}, "chunk_tokens must be an integer"),
        ({"chunk_tokens": 0}, "chunk_tokens must be positive"),
        ({"load_pool_mib": True}, "load_pool_mib must be an integer"),
        ({"save_abandon_timeout_s": 0}, "finite and > 0"),
        ({"save_abandon_timeout_s": float("inf")}, "finite and > 0"),
        ({"save_abandon_timeout_s": "300"}, "number of seconds"),
        ({"rdma_devices": ["rdma0"]}, "comma-separated string"),
    ],
)
def test_config_refuses_bad_settings(overrides, match):
    with pytest.raises(ValueError, match=match):
        parse_mooncake_store_config(_extra(**overrides))


@pytest.mark.parametrize(
    ("pools", "match"),
    [
        # The JSON object itself, not its text.
        (json.dumps({"rdma0": {"master": MASTER, "metadata": METADATA}}), "object"),
        ({}, "non-empty JSON object"),
        (["rdma0"], "non-empty JSON object"),
        ({"rdma0": MASTER}, "'rdma0'"),
        ({"rdma0": {"metadata": METADATA}}, r"pools\['rdma0'\]\.master"),
        ({"rdma0": {"master": "nohost", "metadata": METADATA}}, "host:port"),
        ({"rdma0": {"master": MASTER, "metadata": ""}}, "metadata must be"),
    ],
)
def test_config_refuses_a_bad_pool_table(pools, match):
    with pytest.raises(ValueError, match=match):
        parse_mooncake_store_config(
            _extra(master=None, metadata=None, protocol="rdma", pools=pools)
        )


def test_config_refuses_pools_without_rdma():
    pools = {"rdma0": {"master": MASTER, "metadata": METADATA}}
    with pytest.raises(ValueError, match="a tcp Store client has none"):
        parse_mooncake_store_config(_extra(master=None, metadata=None, pools=pools))


def test_engine_compatibility_refuses_what_phase_one_does_not_move():
    cfg = parse_mooncake_store_config(_extra())
    check_engine_compatibility(cfg, _config())
    state_owning = _config()
    state_owning.hf_config.model_type = "qwen3_next"
    with pytest.raises(ValueError, match="this model resolves to 'qwen'"):
        check_engine_compatibility(cfg, state_owning)
    with pytest.raises(ValueError, match="decode context parallelism"):
        check_engine_compatibility(cfg, _config(decode_context_parallel_size=4))
    odd = parse_mooncake_store_config(_extra(chunk_tokens=6))
    with pytest.raises(ValueError, match="multiple of the KV cache block size 4"):
        check_engine_compatibility(odd, _config())


def test_engine_compatibility_accepts_v41_page_replay():
    config = _config()
    config.enable_encoder_swa_bounded_replay = True
    config.hf_config.model_type = "deepseek_v41"
    cfg = parse_mooncake_store_config(_extra())
    check_engine_compatibility(cfg, config)
    config.decode_context_parallel_size = 2
    with pytest.raises(ValueError, match="decode context parallelism"):
        check_engine_compatibility(cfg, config)


@pytest.mark.parametrize("role_side", ["scheduler", "worker"])
def test_both_sides_refuse_dcp(cluster, role_side):
    config = _config(decode_context_parallel_size=2)
    with pytest.raises(ValueError, match="decode context parallelism"):
        KVConnectorFactory.create_connector(config, role=role_side)


# --- keys --------------------------------------------------------------------


def test_chain_is_the_same_for_list_array_and_ndarray():
    tokens = list(range(1000, 1100))
    expected = keys.chunk_hash_chain(tokens, CHUNK)
    assert len(expected) == (100 // CHUNK) * keys.DIGEST_BYTES
    assert keys.chunk_hash_chain(array.array("i", tokens), CHUNK) == expected
    assert keys.chunk_hash_chain(np.array(tokens, dtype=np.int64), CHUNK) == expected
    assert keys.chunk_hash_chain(tokens, CHUNK) == expected  # deterministic


def test_chain_digests_name_their_whole_prefix():
    tokens = list(range(64))
    full = keys.chunk_hash_chain(tokens, CHUNK)
    # A prefix's chain is a prefix of the chain; a partial chunk is left out.
    assert keys.chunk_hash_chain(tokens[:20], CHUNK) == full[: 2 * keys.DIGEST_BYTES]
    assert keys.chunk_hash_chain(tokens, CHUNK, num_tokens=20) == full[:32]
    # Changing one token changes its chunk's digest and every later one.
    edited = tokens.copy()
    edited[17] += 1
    other = keys.chunk_hash_chain(edited, CHUNK)
    assert other[:32] == full[:32]
    assert all(
        keys.chunk_digest(other, i) != keys.chunk_digest(full, i) for i in range(2, 8)
    )
    assert keys.chunk_hash_chain(tokens, 2 * CHUNK)[:16] != full[:16]
    assert keys.chunk_hash_chain(tokens[:7], CHUNK) == b""


def test_chain_seed_separates_media_prompts():
    tokens = list(range(32))
    text = keys.chunk_hash_chain(tokens, CHUNK)
    assert keys.chain_seed(None) == keys.chain_seed(-1) == bytes(16)
    assert keys.chunk_hash_chain(tokens, CHUNK, seed=keys.chain_seed(-1)) == text
    image_a = keys.chunk_hash_chain(tokens, CHUNK, seed=keys.chain_seed(12345))
    image_b = keys.chunk_hash_chain(tokens, CHUNK, seed=keys.chain_seed(54321))
    assert len({text[:16], image_a[:16], image_b[:16]}) == 3


def test_chain_does_not_pin_the_sequence_array():
    tokens = array.array("i", range(40))
    keys.chunk_hash_chain(tokens, CHUNK)
    tokens.append(7)  # BufferError if a numpy view outlived the call


def test_namespace_fingerprints_the_layout(monkeypatch):
    base = keys.store_namespace(_config(), CHUNK)
    assert base == keys.store_namespace(_config(), CHUNK)
    assert base.startswith("atomkv1-") and len(base) == len("atomkv1-") + 24
    assert keys.store_namespace(_config(), 2 * CHUNK) != base
    assert keys.store_namespace(_config(kv_cache_dtype="bf16"), CHUNK) != base
    assert (
        keys.store_namespace(
            _config(online_quant_config={"global_quant_config": "fp8"}), CHUNK
        )
        != base
    )
    # PP4 x TP1 and PP1 x TP4 have the same world but different layer slices.
    pp4 = keys.store_namespace(_config(pp=4, layers=8), CHUNK)
    assert pp4 != keys.store_namespace(_config(tp=4, layers=8), CHUNK)
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "3,2,2,1")
    assert keys.store_namespace(_config(pp=4, layers=8), CHUNK) != pp4
    assert keys.pp_stage_layer_spans(_config(pp=4, layers=8)) == [
        (0, 3),
        (3, 5),
        (5, 7),
        (7, 8),
    ]


def test_namespace_fingerprints_the_formats_the_gpu_stores(aiter_arch):
    mi355 = keys.store_namespace(_config(), CHUNK)
    assert keys.kv_storage_formats(_config()) == {
        "gfx": "gfx950",
        "kv_cache": "torch.float8_e4m3fn",
        "index_cache": "torch.float8_e4m3fn",
    }
    assert keys.kv_storage_formats(_config(index_cache_dtype="fp4"))["index_cache"] == (
        "fp4"
    )
    bf16_mi355 = keys.store_namespace(_config(kv_cache_dtype="bf16"), CHUNK)
    aiter_arch.gfx = "gfx942"
    # "fp8" is e4m3fnuz here: one byte either way, so only the namespace
    # keeps an MI300X from loading an MI355X's chunk.
    assert keys.kv_storage_formats(_config())["kv_cache"] == "torch.float8_e4m3fnuz"
    assert keys.store_namespace(_config(), CHUNK) != mi355
    # A DSA index cache is fp8 under a bf16 KV cache too.
    assert keys.store_namespace(_config(kv_cache_dtype="bf16"), CHUNK) != bf16_mi355


def test_namespace_fingerprints_rope_overrides_and_revision():
    base = keys.store_namespace(_config(), CHUNK)
    assert keys.store_namespace(_config(), CHUNK) == base
    yarn = _config()
    yarn.hf_config.rope_parameters = {"rope_type": "yarn", "factor": 4.0}
    assert keys.store_namespace(yarn, CHUNK) != base
    theta = _config()
    theta.hf_config.rope_theta = 1_000_000.0
    assert keys.store_namespace(theta, CHUNK) != base
    # Any --hf-overrides field, e.g. DeepSeek-V3.2's index sharing.
    overridden = _config(hf_overrides={"use_index_cache": True, "index_topk_freq": 4})
    assert keys.store_namespace(overridden, CHUNK) != base
    revised = _config()
    revised.hf_config._commit_hash = "0123abcd"
    assert keys.store_namespace(revised, CHUNK) != base


@pytest.mark.parametrize(
    ("field", "values"),
    [
        # MiMo-V2's sliding-window layers rotate K with a base of their own.
        ("swa_rope_theta", (10_000.0, 40_000.0)),
        # MiMo-V2 scales V on its way into the cache.
        ("attention_value_scale", (0.707, 1.0)),
    ],
)
def test_namespace_fingerprints_how_mimo_v2_encodes_k_and_v(field, values):
    namespaces = set()
    for value in values:
        config = _config()
        config.hf_config.rope_theta = 5_000_000.0
        setattr(config.hf_config, field, value)
        # As `Config` ships it to the scheduler and the workers.
        config.offload_kv_encoding = offcfg.snapshot_kv_encoding(config.hf_config)
        namespaces.add(keys.store_namespace(config, CHUNK))
    # Same geometry, so the same chunk size: only the namespace tells them apart.
    assert len(namespaces) == 2


def test_namespace_hashes_the_kv_encoding_the_config_snapshotted():
    shipped = _config()
    shipped.hf_config.rope_parameters = {"rope_type": "default", "rope_theta": 1e4}
    shipped.offload_kv_encoding = offcfg.snapshot_kv_encoding(shipped.hf_config)
    scheduler, worker = copy.deepcopy(shipped), copy.deepcopy(shipped)
    # What llama.py writes into the live config while a worker builds it.
    worker.hf_config.rope_parameters["original_max_position_embeddings"] = 8192
    assert keys.store_namespace(scheduler, CHUNK) == keys.store_namespace(worker, CHUNK)
    # Without the snapshot the two diverge and every lookup would miss.
    del scheduler.offload_kv_encoding, worker.offload_kv_encoding
    assert keys.store_namespace(scheduler, CHUNK) != keys.store_namespace(worker, CHUNK)


def test_the_kv_encoding_snapshot_never_raises():
    hf = SimpleNamespace(
        rope_scaling={"factor": float("nan"), "type": object()},
        text_config=SimpleNamespace(rope_theta=5e5),
    )
    snapshot = json.loads(offcfg.snapshot_kv_encoding(hf))
    assert snapshot["text_config"]["rope_theta"] == 5e5
    assert snapshot["rope_scaling"]["factor"] != snapshot["rope_scaling"]["factor"]


_KV_LAYOUT_ENV = (
    "ATOM_MLA_PAGE_SIZE",
    "ATOM_USE_TRITON_MLA",
    "ATOM_USE_TRITON_MLA_SHUFFLE_KV",
    "ATOM_USE_UNIFIED_ATTN",
    "ATOM_FORCE_ATTN_TRITON",
)


@pytest.mark.parametrize(
    "env",
    [
        # Segmented MLA: every token's nope, then every token's pe, per block.
        {"ATOM_MLA_PAGE_SIZE": "64"},
        # The Triton MLA backend's shuffled view of the same allocation.
        {"ATOM_USE_TRITON_MLA": "1", "ATOM_USE_TRITON_MLA_SHUFFLE_KV": "1"},
        # The MHA kernels' block becomes the scheduler's.
        {"ATOM_USE_UNIFIED_ATTN": "1"},
        # fp8 MHA KV under one fixed scale instead of per-token scales.
        {"ATOM_FORCE_ATTN_TRITON": "1"},
    ],
)
def test_namespace_fingerprints_the_kv_layout_the_environment_selects(monkeypatch, env):
    # Same block size and bytes per block, arranged differently: a load checks
    # only the size, so only the namespace keeps the layouts apart.
    for name in _KV_LAYOUT_ENV:
        monkeypatch.delenv(name, raising=False)
    config = _config(kv_cache_block_size=64)
    base = keys.store_namespace(config, 256)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert keys.store_namespace(config, 256) != base


def test_key_spellings():
    digest = bytes(range(16))
    assert keys.chunk_keys("ns", 2, 4, digest, 0, 1) == [f"ns/w2of4/{digest.hex()}"]
    assert (
        keys.chunk_keys("ns", 1, 2, digest * 3, 1, 3)
        == [f"ns/w1of2/{digest.hex()}"] * 2
    )
    probe = keys.probe_key("ns", 2, "abc")
    assert probe == "ns/probe/w2/abc" and not probe.startswith("ns/w")


def test_keys_are_the_ones_atomesh_looks_up():
    # atom/mesh/src/kv_storage/keys.rs asserts the same digests and keys.
    for chunk_tokens, want in [
        (16, "b4f719a070effaaae20d233b3341c77d"),
        (64, "a1aef9c4be290e35c90734297b3e6c8a"),
        (256, "368bbb8bdb74a66c980c2a9762fef7fa"),
    ]:
        assert keys.chunk_hash_chain(range(chunk_tokens), chunk_tokens).hex() == want
    namespace = "atomkv1-0123456789abcdef01234567"
    hashes = keys.chunk_hash_chain([(i * 7919) % 150000 for i in range(53)], 16)
    digests = (
        "48a73da894d8d0ef643123150b31991e",
        "a53c74ba1da5cce48218d8a3729dc7a1",
        "bdff5c9bb8a712526c9ad1e28caa2a8e",
    )
    for rank in (0, 1):
        assert keys.chunk_keys(namespace, rank, 8, hashes, 0, 3) == [
            f"{namespace}/w{rank}of8/{digest}" for digest in digests
        ]
    assert len(hashes) == 3 * keys.DIGEST_BYTES


# --- client ------------------------------------------------------------------


def _client(**overrides):
    fields = {
        "local_hostname": "10.0.0.2",
        "metadata_server": METADATA,
        "master_server_addr": MASTER,
        "protocol": "rdma",
        "rdma_devices": "rdma3",
    }
    fields.update(overrides)
    return store_client.MooncakeStoreClient(**fields)


def test_client_is_a_pure_zero_copy_client(cluster):
    client = _client()
    # global_segment_size=0 and local_buffer_size=0, positionally.
    assert cluster.stores[0].setup_args == (
        "10.0.0.2",
        METADATA,
        0,
        0,
        "rdma",
        "rdma3",
        MASTER,
    )
    client.close()
    client.close()
    assert cluster.stores[0].closed


def test_client_setup_and_registration_failures_name_the_cause(cluster):
    cluster.setup_rc = store_client.RPC_FAIL
    with pytest.raises(RuntimeError, match=f"RPC_FAIL.*master={MASTER}.*rdma3"):
        _client()
    # The client whose setup failed is closed, not left behind with whatever
    # setup started; and one whose close raises still reports the setup.
    assert cluster.stores[-1].closed
    cluster.raise_on = "close"
    with pytest.raises(RuntimeError, match="RPC_FAIL"):
        _client()
    cluster.raise_on = None
    cluster.setup_rc = 0
    client = _client()
    client._store.register_rc = store_client.INVALID_PARAMS
    with pytest.raises(RuntimeError, match="HBM needs amdgpu peer memory"):
        client.register(0x1000, 4096)


def test_client_lookups_are_batched_in_order(cluster, monkeypatch):
    monkeypatch.setattr(store_client, "_LOOKUP_BATCH_KEYS", 3)
    client = _client()
    store = cluster.stores[0]
    store.objects.update({"k1": b"x", "k4": b"x"})
    store.exist_codes["k5"] = store_client.RPC_FAIL
    assert client.exists([f"k{i}" for i in range(7)]) == [0, 1, 0, 0, 1, -900, 0]
    assert [len(call[1]) for call in store.calls if call[0] == "exists"] == [3, 3, 1]
    assert client.stats()["counts"]["exists_calls"] == 3
    assert client.stats()["failures"] == {"exists:RPC_FAIL(-900)": 1}


def test_client_refuses_duplicate_keys_and_short_answers(cluster):
    client = _client()
    with pytest.raises(store_client.CallRefused, match="unique"):
        client.put(["a", "a"], [1, 2], [8, 8])
    with pytest.raises(store_client.CallRefused, match="unique"):
        client.get(["a", "a"], [1, 2], [8, 8])
    assert [call[0] for call in cluster.stores[0].calls] == []  # never called
    client._store.batch_get_into = lambda *args: []
    with pytest.raises(RuntimeError, match="0 results for 1 keys"):
        client.get(["a"], [1], [8])


def test_result_codes():
    assert store_client.describe(-704) == "OBJECT_NOT_FOUND(-704)"
    assert store_client.describe(-12345) == "rc=-12345"
    wait = store_client.BATCH_WAIT_S
    for seconds in (0.001, wait - 0.01, wait, 3 * wait):
        assert store_client.buffer_settled(0, seconds)
        assert store_client.buffer_settled(4096, seconds)
        for code in (-200, -600, -703, -704, -705, -706, -707, -900, -901):
            assert store_client.buffer_settled(code, seconds)
        # Early status-query and partial-submit failures can leave payload
        # work outstanding. Elapsed time supplies no completion evidence.
        for code in (store_client.TRANSFER_FAIL, -1, -702):
            assert not store_client.buffer_settled(code, seconds)


def test_call_clock_counts_a_wall_clock_step(monkeypatch):
    clock = store_client.CallClock()
    assert 0 <= clock.seconds() < 1
    # Mooncake's batch wait runs on the wall clock: a step forward shortens it.
    wall = time.time()
    monkeypatch.setattr(store_client.time, "time", lambda: wall + 61)
    assert clock.seconds() >= 61


# --- pool --------------------------------------------------------------------


def _pool(cluster, *, save=2, load=3):
    client = _client(protocol="tcp", rdma_devices="")
    return TransferSlotPool(
        device="cpu",
        chunk_bytes=CHUNK_BYTES,
        save_bytes=save * SLOT,
        load_bytes=load * SLOT + SLOT - 1,
        client=client,
    )


def test_pool_geometry_and_registration(cluster):
    pool = _pool(cluster)
    assert pool.slot_stride == SLOT
    assert (pool.capacity("save"), pool.capacity("load")) == (2, 3)
    assert pool.base_ptr % (2 << 20) == 0
    assert cluster.stores[0].registered == {pool.base_ptr: 5 * SLOT}
    slots = pool.acquire("save", 2) + pool.acquire("load", 3)
    assert [s.ptr - pool.base_ptr for s in slots] == [i * SLOT for i in range(5)]
    assert all(s.tensor.numel() == CHUNK_BYTES for s in slots)
    pool.release(slots)
    pool.close()
    pool.close()
    assert cluster.stores[0].registered == {}
    with pytest.raises(RuntimeError, match="closed"):
        pool.acquire("save", 1)


def test_pool_refuses_a_region_without_a_slot(cluster):
    with pytest.raises(ValueError, match="save_pool_mib is smaller than one"):
        TransferSlotPool(
            device="cpu",
            chunk_bytes=CHUNK_BYTES,
            save_bytes=SLOT - 1,
            load_bytes=SLOT,
            client=_client(),
        )


def test_pool_acquire_waits_for_a_release(cluster):
    pool = _pool(cluster)
    held = pool.acquire("save", 2)
    got = []
    waiter = threading.Thread(target=lambda: got.extend(pool.acquire("save", 1)))
    waiter.start()
    time.sleep(0.05)
    assert got == []
    pool.release(held[:1])
    waiter.join(timeout=5)
    assert got == held[:1]
    with pytest.raises(RuntimeError, match="not held"):
        pool.release(held[:1] + held[:1])
    with pytest.raises(ValueError, match="3 slots of the 2-slot save region"):
        pool.acquire("save", 3)


def test_a_window_is_at_most_a_quarter_of_its_region(cluster):
    pool = _pool(cluster, save=2, load=16)
    assert [pool.window("load", threads) for threads in (1, 2, 4, 8, 32)] == [
        4,
        4,
        4,
        2,
        1,
    ]
    assert pool.window("save", 1) == 1
    # A transfer that never settled leaves the rest of the region working.
    pool.quarantine(pool.acquire("load", 4))
    assert pool.usable("load") == 12 and pool.window("load", 1) == 3


def test_quarantined_slots_never_come_back(cluster, caplog):
    pool = _pool(cluster)
    held = pool.acquire("save", 2)
    with caplog.at_level(logging.INFO, logger="atom"):
        pool.quarantine(held, reason="test")
        assert (pool.usable("save"), pool.quarantined("save")) == (0, 2)
        with pytest.raises(SlotPoolExhausted, match="0 usable slots of 2"):
            pool.acquire("save", 1)
        # Reported once, as an error: every save of this worker now fails.
        pool.quarantine(pool.acquire("load", 1), reason="test")
        errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
        assert errors == [
            (
                "Mooncake Store offload: every save slot of this worker is out "
                "of use; its saves fail at once for good"
            )
        ]
    # No time brings them back: nothing bounds how late an RDMA access lands.
    assert (pool.usable("save"), pool.quarantined("save")) == (0, 2)
    assert (pool.usable("load"), pool.quarantined("load")) == (2, 1)


def test_closing_a_pool_with_a_quarantined_slot_keeps_its_memory(cluster, caplog):
    pool = _pool(cluster)
    [store] = cluster.stores
    backing = pool._backing
    pool.quarantine(pool.acquire("load", 1), reason="test")
    with caplog.at_level(logging.WARNING, logger="atom"):
        pool.close()
    # Registered and referenced for the life of the process: a late RDMA
    # transfer into a quarantined slot lands in memory nothing else is given.
    assert store.registered == {pool.base_ptr: pool.nbytes}
    assert ("unregister", pool.base_ptr) not in store.calls
    assert pool_mod._UNSETTLED_ALLOCATIONS == [backing]
    assert any(
        "stay registered and allocated" in r.getMessage() for r in caplog.records
    )
    with pytest.raises(RuntimeError, match="closed"):
        pool.acquire("save", 1)


def test_closing_a_pool_with_a_leased_slot_keeps_its_memory(cluster):
    pool = _pool(cluster)
    pool.acquire("save", 1)  # a transfer that never came back
    pool.close()
    assert cluster.stores[0].registered == {pool.base_ptr: pool.nbytes}
    assert len(pool_mod._UNSETTLED_ALLOCATIONS) == 1


def test_quarantine_retires_slots_and_wakes_waiters(cluster):
    pool = _pool(cluster)
    held = pool.acquire("save", 2)
    outcome = []

    def wait_for_two():
        try:
            pool.acquire("save", 2)
        except SlotPoolExhausted as exc:
            outcome.append(exc)

    waiter = threading.Thread(target=wait_for_two)
    waiter.start()
    time.sleep(0.05)
    pool.quarantine(held[:1], reason="test")
    waiter.join(timeout=5)
    assert outcome and "1 usable slots of 2 (1 quarantined)" in str(outcome[0])
    assert (pool.usable("save"), pool.quarantined("save")) == (1, 1)
    assert pool.window("save", 1) == 1
    pool.release(held[1:])
    assert pool.acquire("save", 1) == held[1:]


# --- NIC per worker (fake sysfs of pit2-p03-g40) ------------------------------

# HIP ordinal -> GPU BDF, and the BDF of the NIC behind the same PCIe switch.
GPU_BDF = ["75", "05", "65", "15", "f5", "85", "e5", "95"]
NIC_BDF = {
    f"rdma{i}": bus
    for i, bus in enumerate(["09", "19", "69", "79", "89", "99", "e9", "f9"])
}
POOLS = {
    "rdma2": {"master": "10.0.0.1:26251", "metadata": "http://10.0.0.1:26280/metadata"},
    "rdma3": {"master": "10.0.0.1:26351", "metadata": "http://10.0.0.1:26380/metadata"},
}


def _root_complex(bus: str) -> str:
    return f"pci0000:{bus[0]}0"


def _make_gpu(path: Path):
    path.mkdir(parents=True)
    (path / "vendor").write_text("0x1002\n")
    (path / "class").write_text("0x120000\n")


def _make_node(root: Path, *, inactive=()):
    """A sysfs tree: per GPU one host bridge and one switch shared with a NIC."""
    devices = root / "devices"
    pci = root / "bus/pci/devices"
    ib = root / "class/infiniband"
    pci.mkdir(parents=True)
    ib.mkdir(parents=True)
    for bus in GPU_BDF:
        top = bus[0]
        gpu = devices / _root_complex(bus) / f"0000:{top}0:01.1/0000:{top}1:00.0"
        gpu = gpu / f"0000:{top}2:00.0/0000:{bus}:00.0"
        _make_gpu(gpu)
        (pci / f"0000:{bus}:00.0").symlink_to(gpu)
    for name, bus in NIC_BDF.items():
        top = bus[0]
        nic_dir = devices / _root_complex(bus) / f"0000:{top}0:01.1/0000:{top}1:00.0"
        nic_dir = nic_dir / f"0000:{top}2:01.0/0000:{bus}:00.0"
        nic_dir.mkdir(parents=True)
        node = ib / name
        (node / "ports/1").mkdir(parents=True)
        state = "1: DOWN" if name in inactive else "4: ACTIVE"
        (node / "ports/1/state").write_text(state + "\n")
        (node / "device").symlink_to(nic_dir)
    return pci, ib


def _nic_cfg(rdma_devices="", owners="", pools=None):
    return SimpleNamespace(
        rdma_devices=tuple(nic.parse_device_list(rdma_devices)),
        owner_rdma_devices=tuple(nic.parse_device_list(owners)),
        pools=pools or {},
    )


def test_rail_rdma_device_follows_the_pci_tree_not_the_gpu_ordinal(tmp_path):
    pci, ib = _make_node(tmp_path)
    picked = [
        nic.rail_rdma_device(f"0000:{bus}:00.0", ib_root=ib, pci_root=pci)
        for bus in GPU_BDF
    ]
    # HIP GPU 0 is bus 0x75, whose switch holds rdma3, not rdma0.
    assert picked == [f"rdma{i}" for i in (3, 0, 2, 1, 7, 4, 6, 5)]


def test_rail_rdma_device_skips_inactive_nics_and_refuses_guesses(tmp_path):
    pci, ib = _make_node(tmp_path, inactive={"rdma3"})
    with pytest.raises(ValueError, match="cannot tell GPU 0000:75:00.0's NIC"):
        nic.rail_rdma_device("0000:75:00.0", ib_root=ib, pci_root=pci)
    with pytest.raises(ValueError, match="not in"):
        nic.rail_rdma_device("0000:aa:00.0", ib_root=ib, pci_root=pci)


def test_rail_rdma_device_refuses_a_nic_under_another_root_port(tmp_path):
    pci, ib = _make_node(tmp_path, inactive={"rdma3"})
    # rdma8 hangs off another root port of GPU 0x75's host bridge.
    port = tmp_path / "devices/pci0000:70/0000:70:03.1/0000:7a:00.0/0000:7b:01.0"
    (port / "0000:7c:00.0").mkdir(parents=True)
    (ib / "rdma8/ports/1").mkdir(parents=True)
    (ib / "rdma8/ports/1/state").write_text("4: ACTIVE\n")
    (ib / "rdma8/device").symlink_to(port / "0000:7c:00.0")
    with pytest.raises(ValueError, match=r"shared path depth: .*rdma8:"):
        nic.rail_rdma_device("0000:75:00.0", ib_root=ib, pci_root=pci)
    (ib / "rdma3/ports/1/state").write_text("4: ACTIVE\n")
    assert nic.rail_rdma_device("0000:75:00.0", ib_root=ib, pci_root=pci) == "rdma3"


# GPU bus: its NIC, and the two endpoints' ports below the upper switch.
TWO_LEVEL = {
    "75": ("rdma0", "72:00.0/73:00.0/74:00.0", "72:00.0/73:00.0/74:01.0", "76"),
    "79": ("rdma1", "72:01.0/77:00.0/78:00.0", "72:01.0/77:00.0/78:01.0", "7a"),
}


def _two_level_node(root: Path):
    """Root port -> upper switch -> per GPU a lower switch holding its NIC."""
    pci, ib = root / "bus/pci/devices", root / "class/infiniband"
    pci.mkdir(parents=True)
    ib.mkdir(parents=True)
    upper = root / "devices/pci0000:70/0000:70:01.1/0000:71:00.0"
    for gpu_bus, (name, gpu_ports, nic_ports, nic_bus) in TWO_LEVEL.items():
        gpu = upper.joinpath(*(f"0000:{p}" for p in gpu_ports.split("/")))
        nic_dir = upper.joinpath(*(f"0000:{p}" for p in nic_ports.split("/")))
        _make_gpu(gpu / f"0000:{gpu_bus}:00.0")
        (nic_dir / f"0000:{nic_bus}:00.0").mkdir(parents=True)
        (pci / f"0000:{gpu_bus}:00.0").symlink_to(gpu / f"0000:{gpu_bus}:00.0")
        (ib / name / "ports/1").mkdir(parents=True)
        (ib / name / "ports/1/state").write_text("4: ACTIVE\n")
        (ib / name / "device").symlink_to(nic_dir / f"0000:{nic_bus}:00.0")
    return pci, ib


@pytest.mark.parametrize("lost", ["down", "missing"])
def test_rail_rdma_device_refuses_another_gpus_nic_when_its_own_is_lost(tmp_path, lost):
    # The other GPU's NIC shares this GPU's upper switch, deeper than its root port.
    pci, ib = _two_level_node(tmp_path)

    def pick(bus):
        return nic.rail_rdma_device(f"0000:{bus}:00.0", ib_root=ib, pci_root=pci)

    assert [pick("75"), pick("79")] == ["rdma0", "rdma1"]
    if lost == "down":
        (ib / "rdma0/ports/1/state").write_text("1: DOWN\n")
    else:
        shutil.rmtree(ib / "rdma0")
    with pytest.raises(ValueError, match=r"rdma1, is closer to GPU 0000:79:00.0$"):
        pick("75")
    assert pick("79") == "rdma1"


def test_rail_rdma_device_refuses_two_equally_close_nics(tmp_path):
    pci, ib = _make_node(tmp_path)
    twin = ib / "rdma8"
    (twin / "ports/1").mkdir(parents=True)
    (twin / "ports/1/state").write_text("4: ACTIVE\n")
    (twin / "device").symlink_to((ib / "rdma3/device").resolve())
    with pytest.raises(ValueError, match=r"rdma3:\d+, rdma4:\d+.*rdma8:\d+"):
        nic.rail_rdma_device("0000:75:00.0", ib_root=ib, pci_root=pci)


@pytest.fixture
def node(tmp_path, monkeypatch):
    pci, ib = _make_node(tmp_path)
    monkeypatch.setattr(nic, "_IB_SYSFS_ROOT", ib)
    monkeypatch.setattr(nic, "gpu_pci_bdf", lambda index: f"0000:{GPU_BDF[index]}:00.0")
    real = nic.rail_rdma_device
    # Keyword defaults were bound at import; rebind to the fake tree.
    monkeypatch.setattr(
        nic, "rail_rdma_device", lambda bdf: real(bdf, ib_root=ib, pci_root=pci)
    )
    return ib


def test_requester_device_defaults_to_the_topology(node):
    cfg = _nic_cfg()
    assert [nic.requester_rdma_device(i, cfg) for i in range(4)] == [
        "rdma3",
        "rdma0",
        "rdma2",
        "rdma1",
    ]


def test_requester_device_override_is_indexed_by_gpu_ordinal(node):
    table = "rdma0,rdma1,rdma2,rdma3,rdma0,rdma1,rdma2,rdma3"
    cfg = _nic_cfg(table)
    assert [nic.requester_rdma_device(i, cfg) for i in range(8)] == table.split(",")
    assert nic.requester_rdma_device(3, _nic_cfg(" rdma5 ")) == "rdma5"
    with pytest.raises(ValueError, match="has none for GPU 2"):
        nic.requester_rdma_device(2, _nic_cfg("rdma0,rdma1"))
    with pytest.raises(ValueError, match="'mlx5_9'.*does not exist"):
        nic.requester_rdma_device(0, _nic_cfg("mlx5_9"))


def test_requester_device_never_shares_an_owner_nic(node):
    cfg = _nic_cfg(owners="rdma4,rdma5,rdma6,rdma7")
    assert nic.requester_rdma_device(0, cfg) == "rdma3"
    with pytest.raises(ValueError, match="'rdma7'.*Store owner"):
        nic.requester_rdma_device(4, cfg)


def test_requester_device_shares_the_owner_nic_of_its_own_pool(node):
    cfg = _nic_cfg(owners="rdma0,rdma1,rdma2,rdma3", pools=POOLS)
    assert nic.requester_rdma_device(0, cfg) == "rdma3"


def test_requester_device_names_its_override_when_the_topology_cannot_tell(
    tmp_path, monkeypatch
):
    pci, ib = _make_node(tmp_path, inactive={"rdma3"})
    monkeypatch.setattr(nic, "gpu_pci_bdf", lambda index: f"0000:{GPU_BDF[index]}:00.0")
    real = nic.rail_rdma_device
    monkeypatch.setattr(
        nic, "rail_rdma_device", lambda bdf: real(bdf, ib_root=ib, pci_root=pci)
    )
    with pytest.raises(ValueError, match=r"cannot tell .*; set mooncake_store\.rdma_"):
        nic.requester_rdma_device(0, _nic_cfg())
    monkeypatch.setattr(nic, "_IB_SYSFS_ROOT", ib)
    assert nic.requester_rdma_device(0, _nic_cfg("rdma0")) == "rdma0"  # it still wins


def test_parse_device_list():
    assert nic.parse_device_list(" rdma0, ,rdma1,") == ["rdma0", "rdma1"]
    assert nic.parse_device_list("") == []


# --- lookup ------------------------------------------------------------------


def _store_chunks(cluster, hashes, chunks, *, rank=0, world=1, master=MASTER):
    namespace = keys.store_namespace(_config(pp=world), CHUNK)
    objects = cluster.objects.setdefault(master, {})
    for index in chunks:
        objects[_key(hashes, index, rank=rank, world=world, namespace=namespace)] = (
            bytes(CHUNK_BYTES)
        )


def _wait_store_answer(lookup, sid):
    """Wait outside admission so synchronous Store assertions consume a ready RPC."""
    with lookup.lock:
        future = lookup.pending.get(sid)
    if future is not None:
        # The scheduler never performs this wait. These tests inspect backend
        # answers/backoff after the actual daemon has completed its fake RPC.
        try:
            future.result(timeout=5)
        except Exception as error:  # noqa: BLE001
            assert future.done(), f"Store test RPC did not finish: {error}"


def _completed_lookup(lookup, seq, lookup_id=None):
    sid = lookup_id or str(seq.id)
    lookup.submit(seq, sid)
    _wait_store_answer(lookup, sid)
    return lookup.lookup(seq, lookup_id)


def _completed_match(scheduler, seq):
    if scheduler._lookup_len(seq) <= 0:
        return scheduler.get_num_new_matched_tokens(seq)
    scheduler.prefetch_lookups([seq])
    _wait_store_answer(scheduler._lookup_client, str(seq.id))
    return scheduler.get_num_new_matched_tokens(seq)


def test_scheduler_opens_its_store_client_on_the_first_lookup(cluster):
    scheduler = MooncakeStoreOffloadScheduler(_config())
    scheduler._min_load_tokens = 0
    assert cluster.stores == []  # every PP stage builds one; only the head asks
    hashes = _hashes(40)
    _store_chunks(cluster, hashes, range(5))
    assert _completed_match(scheduler, _seq(1, 41)) == (40, True)
    [store] = cluster.stores
    # Lookups are master RPCs: always tcp, no NIC.
    assert store.setup_args == ("10.0.0.2", METADATA, 0, 0, "tcp", "", MASTER)


def test_lookup_is_the_prefix_every_rank_holds(cluster):
    scheduler = MooncakeStoreOffloadScheduler(_config(pp=2))
    lookup = scheduler._lookup_client
    hashes = _hashes(48)
    _store_chunks(cluster, hashes, range(6), rank=0, world=2)
    _store_chunks(cluster, hashes, [0, 1, 3, 4, 5], rank=1, world=2)  # hole at 2
    assert _completed_lookup(lookup, _seq(0, 48)) == 2 * CHUNK
    _store_chunks(cluster, hashes, [2], rank=1, world=2)
    assert _completed_lookup(lookup, _seq(0, 48)) == 6 * CHUNK
    assert _completed_lookup(lookup, _seq(0, 52)) == 6 * CHUNK  # partial tail not asked
    assert _completed_lookup(lookup, _seq(0, 7)) == 0  # shorter than a chunk
    [store] = cluster.stores
    # One RPC per lookup: the taint marker, then every rank's chunks
    # rank-major, the partial chunk never asked about.
    asked = [call[1] for call in store.calls if call[0] == "exists"]
    assert [len(batch) for batch in asked] == [13, 13, 13]
    assert {batch[0] for batch in asked} == {keys.STORE_TAINT_KEY}


def test_lookup_counts_rank_objects_past_the_shared_prefix(
    cluster, scheduler_clock, caplog
):
    scheduler = MooncakeStoreOffloadScheduler(_config(pp=2))
    lookup = scheduler._lookup_client
    hashes = _hashes(48)
    _store_chunks(cluster, hashes, range(6), rank=0, world=2)
    _store_chunks(cluster, hashes, [0, 1, 3, 4, 5], rank=1, world=2)  # hole at 2
    assert _completed_lookup(lookup, _seq(0, 48)) == 2 * CHUNK
    # Rank 0's chunks 2-5 are stranded: stored, unusable while rank 1 lacks 2.
    assert (
        lookup.backend.lookups,
        lookup.backend.uneven_lookups,
        lookup.backend.stranded_objects,
    ) == (
        1,
        1,
        4,
    )
    _store_chunks(cluster, hashes, [2], rank=1, world=2)
    assert _completed_lookup(lookup, _seq(0, 48)) == 6 * CHUNK
    assert (
        lookup.backend.lookups,
        lookup.backend.uneven_lookups,
        lookup.backend.stranded_objects,
    ) == (
        2,
        1,
        4,
    )
    with caplog.at_level(logging.INFO, logger="atom"):
        _completed_lookup(lookup, _seq(0, 48))
        assert not any("LOOKUP-STATS" in r.getMessage() for r in caplog.records)
        scheduler_clock.now += scheduler_mod._LOOKUP_STATS_INTERVAL_S
        _completed_lookup(lookup, _seq(0, 48))
    assert [
        r.getMessage() for r in caplog.records if "LOOKUP-STATS" in r.getMessage()
    ] == ["[OFFLOAD-LOOKUP-STATS] lookups=4 uneven_lookups=1 stranded_objects=4"]


def test_lookup_answers_nothing_on_any_store_error(cluster):
    scheduler = MooncakeStoreOffloadScheduler(_config())
    hashes = _hashes(24)
    _store_chunks(cluster, hashes, range(3))
    lookup = scheduler._lookup_client
    assert _completed_lookup(lookup, _seq(0, 24)) == 24
    [store] = cluster.stores
    store.exist_codes[next(iter(cluster.objects[MASTER]))] = store_client.RPC_FAIL
    assert _completed_lookup(lookup, _seq(0, 24)) is None
    store.exist_codes.clear()
    store.raise_on = "exists"
    lookup.backend._pools[0].paused_until = 0.0  # past the pause the failure started
    assert _completed_lookup(lookup, _seq(0, 24)) is None
    assert store.calls[-1][0] == "exists"
    # None is a non-answer: the scheduler does not remember it as a miss.
    lookup.backend._pools[0].paused_until = 0.0
    assert _completed_match(scheduler, _seq(3, 25)) == (0, False)
    assert scheduler._lookup_results == {}


def test_lookup_splits_large_prompts_into_batches(cluster, monkeypatch):
    monkeypatch.setattr(store_client, "_LOOKUP_BATCH_KEYS", 4)
    scheduler = MooncakeStoreOffloadScheduler(_config(pp=2))
    hashes = _hashes(40)
    for rank in range(2):
        _store_chunks(cluster, hashes, range(5), rank=rank, world=2)
    assert _completed_lookup(scheduler._lookup_client, _seq(0, 40)) == 40
    [store] = cluster.stores
    # The taint marker and ten chunk keys.
    assert [len(c[1]) for c in store.calls if c[0] == "exists"] == [4, 4, 3]


def test_lookup_with_per_nic_pools_asks_every_pool(cluster):
    pools = {
        "rdma0": {"master": "10.0.0.1:26051", "metadata": METADATA},
        "rdma1": {"master": "10.0.0.1:26151", "metadata": METADATA},
    }
    extra = _extra(master=None, metadata=None, protocol="rdma", pools=pools)
    lookup = MooncakeStoreOffloadScheduler(_config(pp=2, extra=extra))._lookup_client
    hashes = _hashes(32)
    # Each stage's NIC routes its chunks to its own pool.
    _store_chunks(cluster, hashes, range(4), rank=0, world=2, master="10.0.0.1:26051")
    _store_chunks(cluster, hashes, range(4), rank=1, world=2, master="10.0.0.1:26151")
    assert _completed_lookup(lookup, _seq(0, 32)) == 32
    assert sorted(s.setup_args[6] for s in cluster.stores) == [
        "10.0.0.1:26051",
        "10.0.0.1:26151",
    ]
    # A pool that errs is outvoted where another pool holds the key ...
    cluster.store_of("10.0.0.1:26051").exist_codes = {
        key: store_client.RPC_FAIL for key in cluster.objects["10.0.0.1:26151"]
    }
    assert _completed_lookup(lookup, _seq(0, 32)) == 32
    # ... and is then not asked for a while: the other pool's answers stand,
    # so stage 0's chunks, which only the paused pool holds, are absent.
    cluster.objects["10.0.0.1:26151"].clear()
    assert _completed_lookup(lookup, _seq(0, 32)) == 0
    assert [p.paused_until > 0 for p in lookup.backend._pools] == [True, False]


def _two_pools(world=2):
    pools = {
        "rdma0": {"master": "10.0.0.1:26051", "metadata": METADATA},
        "rdma1": {"master": "10.0.0.1:26151", "metadata": METADATA},
    }
    extra = _extra(master=None, metadata=None, protocol="rdma", pools=pools)
    return MooncakeStoreOffloadScheduler(_config(pp=world, extra=extra))


@pytest.mark.parametrize("failure", ["raise", "codes"])
def test_a_failing_pool_leaves_the_others_answering(cluster, scheduler_clock, failure):
    lookup = _two_pools()._lookup_client
    hashes = _hashes(32)
    # Both stages read pool rdma0; rdma1 holds nothing of this prompt.
    for rank in range(2):
        _store_chunks(cluster, hashes, range(4), rank=rank, world=2)
    assert _completed_lookup(lookup, _seq(0, 32)) == 32
    down = cluster.store_of("10.0.0.1:26151")
    if failure == "raise":
        down.raise_on = "exists"  # its master is down
    else:
        down.exist_codes = {
            key: store_client.RPC_FAIL for key in cluster.objects[MASTER]
        }
    assert _completed_lookup(lookup, _seq(0, 32)) == 32
    asked = len(down.calls)
    # Paused: not asked again for a while, and the hit stands meanwhile.
    scheduler_clock.now += 1.0
    assert _completed_lookup(lookup, _seq(0, 32)) == 32
    assert len(down.calls) == asked


def test_a_pool_that_cannot_connect_leaves_the_others_open(cluster, scheduler_clock):
    lookup = _two_pools()._lookup_client
    hashes = _hashes(32)
    for rank in range(2):
        _store_chunks(cluster, hashes, range(4), rank=rank, world=2)
    cluster.setup_rc_of["10.0.0.1:26151"] = store_client.RPC_FAIL
    assert _completed_lookup(lookup, _seq(0, 32)) == 32
    up = cluster.store_of("10.0.0.1:26051")
    assert not up.closed
    # The pool that failed is tried again only after its pause.
    scheduler_clock.now += scheduler_mod._RECONNECT_INTERVAL_S - 1.0
    assert _completed_lookup(lookup, _seq(0, 32)) == 32
    assert len(cluster.stores) == 2
    del cluster.setup_rc_of["10.0.0.1:26151"]
    scheduler_clock.now += 2.0
    assert _completed_lookup(lookup, _seq(0, 32)) == 32
    assert len(cluster.stores) == 3 and not up.closed


def test_lookups_count_nothing_a_marked_pool_holds(cluster, caplog):
    scheduler = MooncakeStoreOffloadScheduler(_config())
    scheduler._min_load_tokens = 0
    lookup = scheduler._lookup_client
    hashes = _hashes(40)
    _store_chunks(cluster, hashes, range(5))
    assert _completed_lookup(lookup, _seq(0, 41)) == 40
    cluster.objects[MASTER][keys.STORE_TAINT_KEY] = b""
    with caplog.at_level(logging.ERROR, logger="atom"):
        assert _completed_match(scheduler, _seq(1, 41)) == (0, False)
    assert f"carries the taint marker {keys.STORE_TAINT_KEY}" in caplog.text
    [store] = cluster.stores
    asked = len(store.calls)
    # For good, and without asking it again: the marker goes only with the
    # Store, and the Store's memory does not come back with a removed key.
    del cluster.objects[MASTER][keys.STORE_TAINT_KEY]
    assert _completed_lookup(lookup, _seq(2, 41)) == 0
    assert len(store.calls) == asked


def test_a_marked_pool_holds_nothing_beside_pools_that_are_not(cluster):
    lookup = _two_pools()._lookup_client
    hashes = _hashes(32)
    for rank in range(2):
        _store_chunks(cluster, hashes, range(4), rank=rank, world=2)
        _store_chunks(
            cluster, hashes, range(4), rank=rank, world=2, master="10.0.0.1:26151"
        )
    assert _completed_lookup(lookup, _seq(0, 32)) == 32
    cluster.objects[MASTER][keys.STORE_TAINT_KEY] = b""
    # The other pool still holds the prefix.
    assert _completed_lookup(lookup, _seq(0, 32)) == 32
    assert [pool.tainted for pool in lookup.backend._pools] == [True, False]
    # What only the marked pool holds is absent.
    cluster.objects["10.0.0.1:26151"].clear()
    assert _completed_lookup(lookup, _seq(0, 32)) == 0


@pytest.mark.parametrize("code", [store_client.RPC_FAIL, "raise"])
def test_a_pool_that_cannot_say_whether_it_is_marked_answers_nothing(
    cluster, scheduler_clock, code
):
    lookup = MooncakeStoreOffloadScheduler(_config())._lookup_client
    _store_chunks(cluster, _hashes(40), range(5))
    assert _completed_lookup(lookup, _seq(0, 41)) == 40
    [store] = cluster.stores
    if code == "raise":
        store.raise_on = "exists"
    else:
        store.exist_codes[keys.STORE_TAINT_KEY] = code
    assert _completed_lookup(lookup, _seq(0, 41)) is None
    assert lookup.backend._pools[0].paused_until > scheduler_clock.now


def test_a_lookup_answers_what_unanswered_keys_cannot_change(cluster):
    scheduler = MooncakeStoreOffloadScheduler(_config(pp=2))
    lookup = scheduler._lookup_client
    namespace = scheduler._namespace
    hashes = _hashes(48)
    _store_chunks(cluster, hashes, range(6), rank=0, world=2)
    _store_chunks(cluster, hashes, [0, 1, 2, 4, 5], rank=1, world=2)  # 3 absent
    assert _completed_lookup(lookup, _seq(0, 48)) == 3 * CHUNK
    [store] = cluster.stores
    # An error past the hit cannot lengthen it: the hit stands.
    store.exist_codes = {
        _key(hashes, 4, rank=0, world=2, namespace=namespace): store_client.RPC_FAIL
    }
    lookup.backend._pools[0].paused_until = 0.0
    assert _completed_lookup(lookup, _seq(0, 48)) == 3 * CHUNK
    # An error before it could shorten it: no answer.
    store.exist_codes = {
        _key(hashes, 1, rank=0, world=2, namespace=namespace): store_client.RPC_FAIL
    }
    lookup.backend._pools[0].paused_until = 0.0
    assert _completed_lookup(lookup, _seq(0, 48)) is None
    # Neither can an error on the rank whose miss decides the hit.
    store.exist_codes = {
        _key(hashes, 3, rank=1, world=2, namespace=namespace): store_client.RPC_FAIL
    }
    lookup.backend._pools[0].paused_until = 0.0
    assert _completed_lookup(lookup, _seq(0, 48)) is None


def test_a_failed_lookup_pauses_the_next_ones(cluster, scheduler_clock):
    scheduler = MooncakeStoreOffloadScheduler(_config())
    lookup = scheduler._lookup_client
    prompt = _seq(0, 16)
    assert _completed_lookup(lookup, prompt) == 0
    [store] = cluster.stores

    def asked():
        return sum(1 for call in store.calls if call[0] == "exists")

    for failure in ("raise", "code"):
        lookup.backend._pools[0].paused_until = 0.0
        if failure == "raise":
            store.raise_on = "exists"
        else:
            store.exist_codes = {
                _key(_hashes(16), 0, namespace=scheduler._namespace): (
                    store_client.RPC_FAIL
                )
            }
        assert _completed_lookup(lookup, prompt) is None
        store.raise_on, store.exist_codes = None, {}
        calls = asked()
        # A healthy Store again, but each call could block the scheduler
        # thread: inside the pause no lookup reaches it.
        scheduler_clock.now += scheduler_mod._LOOKUP_BACKOFF_S - 0.5
        assert _completed_lookup(lookup, prompt) is None
        assert asked() == calls
        scheduler_clock.now += 1.0
        assert _completed_lookup(lookup, prompt) == 0
        assert asked() == calls + 1


def test_a_lookup_that_blocked_pauses_ten_times_as_long(cluster, scheduler_clock):
    lookup = MooncakeStoreOffloadScheduler(_config())._lookup_client
    assert _completed_lookup(lookup, _seq(0, 16)) == 0
    [store] = cluster.stores

    def dead_master(keys):
        scheduler_clock.now += 4.3  # measured: a dead master holds a call this long
        return [store_client.RPC_FAIL] * len(keys)

    store.batch_is_exist = dead_master
    assert _completed_lookup(lookup, _seq(0, 16)) is None
    assert lookup.backend._pools[0].paused_until == pytest.approx(
        scheduler_clock.now + 43.0
    )


def test_lookup_retries_an_unreachable_store_only_after_a_pause(cluster):
    scheduler = MooncakeStoreOffloadScheduler(_config())
    lookup = scheduler._lookup_client
    cluster.setup_rc = store_client.RPC_FAIL
    assert _completed_lookup(lookup, _seq(0, 16)) is None
    assert _completed_lookup(lookup, _seq(0, 16)) is None
    assert len(cluster.stores) == 1  # no reconnect on every step
    cluster.setup_rc = 0
    lookup.backend._pools[0].paused_until = 0.0
    assert _completed_lookup(lookup, _seq(0, 16)) == 0
    assert len(cluster.stores) == 2


@pytest.mark.parametrize("blocked_s", [31.0, 88.0])
def test_a_connect_that_blocked_pauses_ten_times_as_long(
    cluster, scheduler_clock, monkeypatch, blocked_s
):
    lookup = MooncakeStoreOffloadScheduler(_config())._lookup_client
    setup = FakeStore.setup

    def unanswered_setup(store, *args):
        # Mooncake's setup retries a master that does not answer, holding the
        # scheduler thread (and the GIL) all along, then fails.
        scheduler_clock.now += blocked_s
        store.setup_args = args
        return store_client.RPC_TIMEOUT

    monkeypatch.setattr(FakeStore, "setup", unanswered_setup)
    assert _completed_lookup(lookup, _seq(0, 16)) is None
    # Paused from the failure, not from before the setup that blocked.
    assert lookup.backend._pools[0].paused_until == pytest.approx(
        scheduler_clock.now + 10 * blocked_s
    )
    scheduler_clock.now += 0.01  # the next request's lookup
    assert _completed_lookup(lookup, _seq(0, 16)) is None
    assert len(cluster.stores) == 1
    monkeypatch.setattr(FakeStore, "setup", setup)
    scheduler_clock.now += 10 * blocked_s
    assert _completed_lookup(lookup, _seq(0, 16)) == 0
    assert len(cluster.stores) == 2


def test_a_prompt_too_short_to_load_is_not_looked_up(cluster):
    scheduler = MooncakeStoreOffloadScheduler(_config())
    scheduler._min_load_tokens = 4 * CHUNK
    _store_chunks(cluster, _hashes(40), range(5))
    # Its longest loadable hit, one token short of the prompt and floored to
    # a chunk, is 3 chunks: below the threshold, so the Store is not asked.
    assert scheduler.get_num_new_matched_tokens(_seq(1, 32)) == (0, False)
    assert cluster.stores == []
    # One token more and 4 chunks could load: asked.
    assert _completed_match(scheduler, _seq(2, 33)) == (32, True)
    [store] = cluster.stores
    assert sum(1 for call in store.calls if call[0] == "exists") == 1


def test_a_prompt_of_at_most_one_chunk_is_not_looked_up_with_min_load_zero(cluster):
    scheduler = MooncakeStoreOffloadScheduler(_config())
    scheduler._min_load_tokens = 0
    _store_chunks(cluster, _hashes(40), range(5))
    # At most one chunk: the longest loadable hit is 0, so nothing is asked.
    for n in (1, CHUNK - 1, CHUNK):
        assert not scheduler._lookup_wanted(_seq(n, n))
        assert scheduler.get_num_new_matched_tokens(_seq(100 + n, n)) == (0, False)
    assert cluster.stores == []
    # A second chunk (and one token) makes a chunk loadable: asked.
    for n in (CHUNK + 1, 2 * CHUNK):
        assert scheduler._lookup_wanted(_seq(n, n))
    assert _completed_match(scheduler, _seq(200, 2 * CHUNK))[1] is True


def test_lookup_hashes_a_sequence_prompt_once(cluster):
    scheduler = MooncakeStoreOffloadScheduler(_config())
    seq = _seq(4, 20)
    seq.token_ids.extend([999] * 5)  # generated tokens are not prompt
    assert scheduler._lookup_token_ids(seq) is seq
    assert _completed_lookup(scheduler._lookup_client, seq) == 0
    assert seq._kv_store_chunk_hashes == _hashes(16)
    seq._kv_store_chunk_hashes = b"\x01" * 32  # cached: not hashed again
    assert prompt_chunk_hashes(seq, CHUNK) == b"\x01" * 32
    media = _seq(5, 20, cache_seed=77)
    assert prompt_chunk_hashes(media, CHUNK) != _hashes(16)
    # The salt rides in the keys; the lookup call takes no salt argument.
    assert scheduler._tier_lookup_kwargs(media) == {}
    assert _completed_lookup(scheduler._lookup_client, media) == 0


# --- scheduler metadata -----------------------------------------------------


def _arm_load(scheduler, seq, *, hbm, lmc, end=None):
    sid = str(seq.id)
    scheduler._min_load_tokens = 0
    seq.num_cached_tokens = hbm
    scheduler._load_specs[sid] = LoadSpec(
        hbm_cached_tokens=hbm,
        lmcache_cached_tokens=lmc,
        can_load=True,
        transfer_end_tokens=end,
    )
    scheduler._reqs_need_recv[sid] = seq
    scheduler._lookup_results[sid] = (seq, lmc)
    if isinstance(scheduler, MooncakeStoreOffloadScheduler):
        # As this step's lookup leaves it: fresh, so not confirmed again.
        scheduler._looked_up_at[sid] = scheduler_mod.time.monotonic()


def _install_future(scheduler, scheduler_clock, monkeypatch, future, submitted):
    monkeypatch.setattr(
        async_lookup_mod,
        "time",
        SimpleNamespace(monotonic=lambda: scheduler_clock.now),
    )
    scheduler._lookup_client.renew_executor.shutdown()
    scheduler._lookup_client.renew_executor = SimpleNamespace(
        submit=lambda fn, keys: submitted.append(keys) or future,
        shutdown=lambda: None,
    )


@pytest.mark.parametrize("outcome", ["ready", "ready_polled_late", "timeout", "error"])
@pytest.mark.parametrize("raw", ["1", "true"])
def test_async_renewal_retains_load_then_always_dispatches_the_get(
    cluster, scheduler_clock, monkeypatch, outcome, raw
):
    """No renewal outcome is a data-plane failure: the GET is dispatched.

    A finished renewal (even polled long after), a timeout and an executor
    error all dispatch like the synchronous path; none may reopen saves,
    record a failed load attempt or count a load failure for a transfer that
    never ran.
    """
    from concurrent.futures import Future

    monkeypatch.setenv("ATOM_STORE_ASYNC_RENEW", raw)
    scheduler = MooncakeStoreOffloadScheduler(_config("kv_consumer"))
    assert scheduler._async_renew
    bound = {
        "_renew_before_load",
        "_clear_pending_load",
        "build_connector_meta",
        "has_pending_work",
    }
    assert bound <= set(vars(scheduler))
    seq = _seq(57, 50)
    _arm_load(scheduler, seq, hbm=16, lmc=40)
    scheduler_clock.now += 2.0
    future = Future()
    submitted = []
    _install_future(scheduler, scheduler_clock, monkeypatch, future, submitted)
    for name in ("_reopen_saves", "_record_failed_load_attempt"):
        monkeypatch.setattr(
            scheduler, name, lambda *a, _n=name: pytest.fail(f"{_n} must not run")
        )
    try:
        spec = scheduler._load_specs[str(seq.id)]
        assert scheduler.build_connector_meta().requests == []
        assert scheduler.build_connector_meta().requests == []
        assert len(submitted) == 1
        assert scheduler._load_specs[str(seq.id)] is spec
        assert scheduler._reqs_need_recv[str(seq.id)] is seq
        assert scheduler.has_pending_work()
        if outcome == "ready":
            # A zero-hit renewal still dispatches the GET, whose failure has
            # the existing all-rank completion contract.
            future.set_result(0)
        elif outcome == "ready_polled_late":
            future.set_result(5)
            scheduler_clock.now += 30.0
        elif outcome == "timeout":
            scheduler_clock.now += 1.01
        else:
            future.set_exception(RuntimeError("native RPC failed"))
        [request] = scheduler.build_connector_meta().requests
        assert request.load_operation == LoadOperationId(seq.id, 0)
        assert not scheduler._reqs_need_recv
        assert scheduler.build_connector_meta().requests == []
        assert scheduler.get_statistics()["load_failures"] == 0
        fallback = {"timeout": "timeout", "error": "error"}.get(outcome)
        counters = scheduler._perf_counters
        assert counters["renew_parked"] == 2
        assert {
            k: v for k, v in counters.items() if k.startswith("renew_fallback")
        } == ({f"renew_fallback_{fallback}": 1} if fallback else {})
    finally:
        scheduler.close()


def test_an_async_dispatched_load_keeps_reporting_work_until_its_terminal(
    cluster, scheduler_clock, monkeypatch
):
    from concurrent.futures import Future

    monkeypatch.setenv("ATOM_STORE_ASYNC_RENEW", "1")
    scheduler = MooncakeStoreOffloadScheduler(_config("kv_consumer"))
    seq = _seq(58, 50)
    _arm_load(scheduler, seq, hbm=16, lmc=40)
    scheduler_clock.now += 2.0
    future = Future()
    _install_future(scheduler, scheduler_clock, monkeypatch, future, [])
    try:
        assert scheduler.build_connector_meta().requests == []
        assert scheduler.has_pending_work()  # parked: re-inserted
        future.set_result(5)
        [request] = scheduler.build_connector_meta().requests
        assert not scheduler._reqs_need_recv
        # Handed to workers: the drain keeps polling for its report.
        assert scheduler.has_pending_work()
        assert scheduler.load_finished(request.load_operation)
        assert not scheduler.has_pending_work()
    finally:
        scheduler.close()


@pytest.mark.parametrize("raw", [None, "", "0", "false", "off"])
def test_async_renewal_off_by_default_keeps_the_synchronous_renewal(
    cluster, scheduler_clock, monkeypatch, raw
):
    """Unset and explicitly disabled alike: the class's blocking renewal."""
    if raw is not None:
        monkeypatch.setenv("ATOM_STORE_ASYNC_RENEW", raw)
    scheduler = MooncakeStoreOffloadScheduler(_config("kv_consumer"))
    assert not scheduler._async_renew
    # Off, the methods are the class's own: nothing is bound on the instance.
    bound = {
        "_renew_before_load",
        "_clear_pending_load",
        "build_connector_meta",
        "has_pending_work",
    }
    assert not bound & set(vars(scheduler))
    seq = _seq(57, 50)
    _arm_load(scheduler, seq, hbm=16, lmc=40)
    scheduler_clock.now += 2.0
    renewals = []
    monkeypatch.setattr(
        scheduler._lookup_client,
        "cancel_renewal",
        lambda sid: pytest.fail("flag off must not touch renewal state"),
    )
    scheduler._lookup_client.renew_executor.shutdown()
    scheduler._lookup_client.renew_executor = SimpleNamespace(
        submit=lambda *a: pytest.fail("no async renewal when the flag is off"),
        shutdown=lambda: None,
    )
    monkeypatch.setattr(
        scheduler._lookup_client,
        "renew",
        lambda s, start, end: renewals.append((s, start, end)) or 0,
    )
    try:
        [request] = scheduler.build_connector_meta().requests
        assert renewals == [(seq, 16, 40)]
        assert request.load_operation == LoadOperationId(seq.id, 0)
        assert not scheduler._reqs_need_recv
    finally:
        scheduler.close()


def test_flag_off_hot_paths_never_touch_renewal_state(
    cluster, scheduler_clock, monkeypatch
):
    scheduler = MooncakeStoreOffloadScheduler(_config("kv_consumer"))
    try:
        monkeypatch.setattr(
            scheduler._lookup_client,
            "cancel_renewal",
            lambda sid: pytest.fail("flag off must not touch renewal state"),
        )
        seq = _seq(58, 50)
        _arm_load(scheduler, seq, hbm=16, lmc=40)  # a fresh hit: reuse path
        spec = scheduler._load_specs[str(seq.id)]
        assert scheduler._ensure_lookup_pin(seq, str(seq.id), spec) is True
        scheduler._clear_pending_load(str(seq.id))
    finally:
        scheduler.close()


def test_async_renewal_runs_on_the_real_renewal_executor(
    cluster, scheduler_clock, monkeypatch
):
    """The scheduler builds its own renewal path: no executor stub."""
    monkeypatch.setenv("ATOM_STORE_ASYNC_RENEW", "1")
    scheduler = MooncakeStoreOffloadScheduler(_config("kv_consumer"))
    seq = _seq(57, 50)
    _arm_load(scheduler, seq, hbm=16, lmc=40)
    scheduler_clock.now += 2.0
    client = scheduler._lookup_client
    snapshot, built = client.backend.renew_key_snapshot, []
    monkeypatch.setattr(
        client.backend,
        "renew_key_snapshot",
        lambda *a: built.append(a) or snapshot(*a),
    )
    try:
        with client.backend_slot.take():  # the renewal waits behind this call
            assert scheduler.build_connector_meta().requests == []
            time.sleep(0.05)  # long enough for an unblocked renewal to finish
            assert scheduler.build_connector_meta().requests == []
            assert scheduler._perf_counters["renew_parked"] == 2
            assert str(seq.id) in client._renewals
            # One build, of the load's own range; parked retries do not rebuild.
            assert built == [(seq, 16, 40)]
        deadline = time.monotonic() + 5
        while not (requests := scheduler.build_connector_meta().requests):
            assert time.monotonic() < deadline
            time.sleep(0.001)
        [request] = requests
        assert request.load_operation == LoadOperationId(seq.id, 0)
        assert not client._renewals
        assert not [k for k in scheduler._perf_counters if "fallback" in k]
    finally:
        scheduler.close()


@pytest.mark.parametrize("pp", [1, 2])
@pytest.mark.parametrize(
    "num_tokens,start,end",
    [
        (50, 16, 40),
        (200, 0, 200),
        (200, 32, 33),
        (64, 40, 16),  # start > end
        (64, 32, 32),  # start == end
        (10, 0, 5),  # shorter than one chunk
        (50, 16, 400),  # runs past the end of the prompt
        (200, 190, 400),
    ],
)
def test_async_key_snapshot_asks_the_same_keys_as_the_synchronous_renew(
    cluster, monkeypatch, pp, num_tokens, start, end
):
    scheduler = MooncakeStoreOffloadScheduler(_config("kv_consumer", pp=pp))
    backend = scheduler._lookup_client.backend
    asked = []
    monkeypatch.setattr(
        backend, "_exists_on", lambda pools, keys: asked.append(tuple(keys)) or []
    )
    try:
        seq = _seq(70, num_tokens)
        backend.renew(seq, start, end)
        sync_asked, asked[:] = asked[:], []
        backend.renew_keys(backend.renew_key_snapshot(seq, start, end))
        assert asked == sync_asked
        chunk = backend._chunk_tokens
        if start // chunk < min(end // chunk, num_tokens // chunk):
            assert sync_asked  # the comparison is not vacuous
    finally:
        scheduler.close()


@pytest.mark.parametrize("flag", ["1", None])
def test_real_multi_scheduler_takes_cancels_undispatched_loads_from_its_store_sub(
    cluster, monkeypatch, flag
):
    from atom.kv_transfer.disaggregation.base import KVConnectorSchedulerBase
    from atom.kv_transfer.disaggregation.multi import multi_connector as mc_module

    if flag:
        monkeypatch.setenv("ATOM_STORE_ASYNC_RENEW", flag)
    store = MooncakeStoreOffloadScheduler(_config("kv_consumer"))
    pd = SimpleNamespace(
        is_offload=False, is_producer=False, cancels_undispatched_loads=False
    )
    assert KVConnectorSchedulerBase.cancels_undispatched_loads is False
    monkeypatch.setattr(
        mc_module, "_build_subconnectors", lambda config, role: [pd, store]
    )
    try:
        multi = mc_module.MultiConnectorScheduler(SimpleNamespace())
        assert store.cancels_undispatched_loads is bool(flag)
        assert multi.cancels_undispatched_loads is bool(flag)
    finally:
        store.close()


def test_a_failed_async_renewal_is_logged_exactly_once(
    cluster, scheduler_clock, monkeypatch, caplog
):
    from concurrent.futures import Future

    monkeypatch.setenv("ATOM_STORE_ASYNC_RENEW", "1")
    scheduler = MooncakeStoreOffloadScheduler(_config("kv_consumer"))
    seq = _seq(57, 50)
    _arm_load(scheduler, seq, hbm=16, lmc=40)
    scheduler_clock.now += 2.0
    future = Future()
    future.set_exception(RuntimeError("native RPC failed"))
    _install_future(scheduler, scheduler_clock, monkeypatch, future, [])
    try:
        with caplog.at_level("WARNING", logger="atom"):
            [request] = scheduler.build_connector_meta().requests
        assert request.load_operation == LoadOperationId(seq.id, 0)
        warnings = [r for r in caplog.records if r.levelname == "WARNING"]
        assert len(warnings) == 1
        assert warnings[0].getMessage() == (
            "Mooncake Store lease renewal failed; the load is dispatched "
            "without it: native RPC failed"
        )
        assert scheduler._perf_counters["renew_fallback_error"] == 1
    finally:
        scheduler.close()


def test_save_requests_carry_digests_not_tokens(cluster, make_worker):
    scheduler = MooncakeStoreOffloadScheduler(_config("kv_producer"))
    seq = _seq(6, 30)
    scheduler.update_state_after_alloc(seq)
    seq.num_cached_tokens = 16
    before = time.monotonic()
    [first] = scheduler.build_connector_meta().requests
    assert first.token_ids == [] and first.save_spec.skip_leading_tokens == 0
    assert first.chunk_hashes == _hashes(16)
    # Where the reclaim clock starts, for the workers' source read deadline,
    # on the clock the reclaim runs on, which this boot's workers share.
    assert before <= first.dispatched_at <= time.monotonic()
    clock = scheduler_mod.monotonic_clock_id()
    assert clock is not None and first.dispatch_clock == clock
    worker, _ = make_worker()
    received_at = time.monotonic()
    assert (
        worker._dispatch_time(
            first.dispatched_at, first.dispatch_clock, received_at, "first"
        )
        == first.dispatched_at
    )
    scheduler.save_finished(first.save_operation)
    seq.num_cached_tokens = 30
    [second] = scheduler.build_connector_meta().requests
    assert second.save_spec.skip_leading_tokens == 16
    assert second.chunk_hashes == _hashes(24)  # whole chunks of the prompt only


def test_load_requests_carry_digests_and_publish_the_loaded_prefix(cluster):
    scheduler = MooncakeStoreOffloadScheduler(_config("kv_consumer"))
    seq = _seq(7, 50)
    _arm_load(scheduler, seq, hbm=16, lmc=40)
    [request] = scheduler.build_connector_meta().requests
    assert request.token_ids == [] and request.block_ids == seq.block_table
    assert request.chunk_hashes == _hashes(40)
    assert request.load_operation == LoadOperationId(7, 0)
    assert seq.offload_load_start_tokens == 16
    assert seq.offload_loaded_tokens == 40

    full = _seq(8, 48)
    _arm_load(scheduler, full, hbm=0, lmc=40, end=48)
    [request] = scheduler.build_connector_meta().requests
    assert request.chunk_hashes == _hashes(48)


def test_a_hit_that_waited_for_blocks_is_looked_up_again_before_its_load(
    cluster, scheduler_clock
):
    scheduler = MooncakeStoreOffloadScheduler(_config("offload"))
    scheduler._min_load_tokens = 0
    hashes = _hashes(40)
    _store_chunks(cluster, hashes, range(5))
    seq = _seq(50, 41)
    assert _completed_match(scheduler, seq) == (40, True)
    [store] = cluster.stores

    def asked():
        return sum(1 for call in store.calls if call[0] == "exists")

    # No KV blocks for 100 steps: the hit is reused, the Store not asked again.
    for _ in range(100):
        scheduler_clock.now += 0.5
        assert _completed_match(scheduler, seq) == (40, True)
        assert scheduler.build_connector_meta().requests == []
    assert asked() == 1
    # The lookup's lease ran out long ago, and the Store evicted a chunk.
    namespace = scheduler._namespace
    del cluster.objects[MASTER][_key(hashes, 3, namespace=namespace)]
    scheduler.update_state_after_alloc(seq)
    # Admitted, so parked: asked again right before the get, which renews the
    # leases, and the load dispatched whatever the answer -- only its report
    # wakes the request.
    [request] = scheduler.build_connector_meta().requests
    assert request.load_spec.lmcache_cached_tokens == 40
    assert asked() == 2
    # The worker's get misses chunk 3 and fails the load: the request prefills
    # and its prompt is saved again from the HBM frontier.
    assert scheduler._save_tracker["50"][1] == 40
    assert scheduler.load_failed(request.load_operation)
    assert scheduler._save_tracker["50"][1] == 0
    assert not scheduler.has_pending_work()


@pytest.mark.parametrize(("end", "read"), [(None, range(2, 5)), (48, range(2, 6))])
def test_a_stale_hit_renews_only_the_leases_its_load_reads(
    cluster, scheduler_clock, end, read
):
    scheduler = MooncakeStoreOffloadScheduler(_config("kv_consumer", pp=2))
    seq = _seq(53, 50)
    _arm_load(scheduler, seq, hbm=16, lmc=40, end=end)
    scheduler_clock.now += 5.0  # its lookup's leases have run out
    [request] = scheduler.build_connector_meta().requests
    assert request.load_spec.lmcache_cached_tokens == 40
    [store] = cluster.stores
    # One call: [hbm, transfer end) of every rank, not the whole prompt.
    [asked] = [call[1] for call in store.calls if call[0] == "exists"]
    assert asked == [keys.STORE_TAINT_KEY] + [
        _key(_hashes(48), index, rank=rank, world=2, namespace=scheduler._namespace)
        for rank in range(2)
        for index in read
    ]


def test_a_fresh_hit_is_loaded_without_asking_again(cluster, scheduler_clock):
    scheduler = MooncakeStoreOffloadScheduler(_config("kv_consumer"))
    scheduler._min_load_tokens = 0
    hashes = _hashes(40)
    _store_chunks(cluster, hashes, range(5))
    seq = _seq(51, 41)
    assert _completed_match(scheduler, seq) == (40, True)
    scheduler_clock.now += 0.5
    scheduler.update_state_after_alloc(seq)
    [request] = scheduler.build_connector_meta().requests
    assert request.load_spec.lmcache_cached_tokens == 40
    [store] = cluster.stores
    assert sum(1 for call in store.calls if call[0] == "exists") == 1
    # A stale one that the Store still holds whole is loaded after one more ask.
    again = _seq(52, 41)
    assert _completed_match(scheduler, again) == (40, True)
    scheduler_clock.now += 5.0
    scheduler.update_state_after_alloc(again)
    [request] = scheduler.build_connector_meta().requests
    assert request.load_operation.req_id == 52
    assert sum(1 for call in store.calls if call[0] == "exists") == 3
    scheduler.request_finished(again)
    assert "52" not in scheduler._looked_up_at


def test_a_fresh_hit_is_loaded_in_the_same_build_with_async_renewal(
    cluster, scheduler_clock, monkeypatch
):
    monkeypatch.setenv("ATOM_STORE_ASYNC_RENEW", "1")
    scheduler = MooncakeStoreOffloadScheduler(_config("kv_consumer"))
    assert scheduler._async_renew
    scheduler._min_load_tokens = 0
    _store_chunks(cluster, _hashes(40), range(5))
    seq = _seq(53, 41)
    submitted = []
    submit = scheduler._lookup_client.renew_executor.submit
    monkeypatch.setattr(
        scheduler._lookup_client.renew_executor,
        "submit",
        lambda *a, **k: submitted.append(a) or submit(*a, **k),
    )
    try:
        assert _completed_match(scheduler, seq) == (40, True)
        scheduler_clock.now += 0.5  # within the reuse window: no renewal
        scheduler.update_state_after_alloc(seq)
        [request] = scheduler.build_connector_meta().requests
        assert request.load_spec.lmcache_cached_tokens == 40
        assert submitted == []
        assert scheduler._perf_counters.get("renew_parked", 0) == 0
        assert not scheduler._lookup_client._renewals
    finally:
        scheduler.close()


def _await_store_lookup(offload, seq):
    """Establish an actual asynchronous answer before testing load/forward work."""
    offload.offer_lookups([seq])
    deadline = time.monotonic() + 5.0
    while not offload.lookup_ready(seq) and time.monotonic() < deadline:
        time.sleep(0.005)
    assert offload.lookup_ready(seq), "the real Store lookup did not answer"
    assert offload._lookup_client.answered(str(seq.id))


@pytest.fixture
def store_engine(cluster, monkeypatch, request):
    """The engine's scheduler, prefix caching on, offloading to the Store.

    ``withheld.on`` refuses every allocation, as a full KV cache does: a
    request then waits at the head of the queue on the hit of its first lookup.
    """
    engine = Scheduler(
        MockConfig(
            num_kvcache_blocks=40,
            max_model_len=128,
            max_num_batched_tokens=128,
            enable_prefix_caching=True,
        )
    )
    offload = MooncakeStoreOffloadScheduler(_config("offload"))
    request.addfinalizer(offload.close)
    offload._min_load_tokens = 0
    offload.bind_block_manager(engine.block_manager)
    engine.kv_connector = offload
    withheld = SimpleNamespace(on=False)
    can_allocate = engine.block_manager.can_allocate
    monkeypatch.setattr(
        engine.block_manager,
        "can_allocate",
        lambda seq, **kwargs: -1 if withheld.on else can_allocate(seq, **kwargs),
    )
    return SimpleNamespace(engine=engine, offload=offload, withheld=withheld)


def _park_after_a_wait_for_blocks(cluster, scheduler_clock, store_engine, meanwhile):
    """Admit a 41-token prompt with a 40-token hit after 3 s without KV blocks.

    ``meanwhile`` happens while it waits. Returns the sequence and the load
    the admitting step dispatched.
    """
    engine, offload = store_engine.engine, store_engine.offload
    hashes = _hashes(40)
    _store_chunks(cluster, hashes, range(5))
    seq = Sequence(list(range(41)), BLOCK, sampling_params=SamplingParams())
    engine.add(seq)
    store_engine.withheld.on = True
    _await_store_lookup(offload, seq)
    engine.schedule()  # lookup offered, but no KV blocks
    # Finish the asynchronous answer before simulating its lease expiry.
    assert offload.get_num_new_matched_tokens(seq) == (40, True)
    assert seq.status == SequenceStatus.WAITING
    [store] = cluster.stores
    asked = sum(1 for call in store.calls if call[0] == "exists")
    scheduler_clock.now += 3.0  # its lookup's leases have run out
    key = _key(hashes, 3, namespace=offload._namespace)
    if meanwhile == "evicted":
        del cluster.objects[MASTER][key]
    elif meanwhile == "store_error":
        store.exist_codes[key] = store_client.RPC_FAIL
    elif meanwhile == "lookups_paused":  # another prompt's lookup just failed
        offload._lookup_client.backend._pools[0].paused_until = (
            scheduler_clock.now + 10.0
        )
    store_engine.withheld.on = False
    batch, _ = engine.schedule()
    # Admitted and parked, and its load dispatched in the same step.
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    loads = [r for r in batch.connector_meta_output.requests if r.load_spec]
    assert [r.load_spec.lmcache_cached_tokens for r in loads] == [40]
    # Asked again right before the get, unless lookups are paused.
    again = int(meanwhile != "lookups_paused")
    assert sum(1 for call in store.calls if call[0] == "exists") == asked + again
    return seq, loads[0]


@pytest.mark.parametrize("dispatched", [False, True])
@pytest.mark.parametrize("expired", [False, True])
def test_abort_pending_renewal_cancels_only_undispatched_load(
    cluster, scheduler_clock, monkeypatch, store_engine, dispatched, expired
):
    """Abort through the real scheduler, before and after worker ownership."""
    from concurrent.futures import Future

    engine, offload = store_engine.engine, store_engine.offload
    from atom.utils import envs

    monkeypatch.setenv("ATOM_STORE_ASYNC_RENEW", "1")
    # What __init__ binds with the flag on, for the already-built pair.
    offload._async_renew = envs.ATOM_STORE_ASYNC_RENEW
    offload.cancels_undispatched_loads = offload._async_renew
    offload._pending_loads = {}
    offload._renew_before_load = offload._renew_before_load_async
    offload._clear_pending_load = offload._clear_pending_load_async
    offload.build_connector_meta = offload._build_connector_meta_async
    engine._finish_rejected_waiting = engine._finish_rejected_waiting_cancelling
    assert offload._async_renew
    _store_chunks(cluster, _hashes(40), range(5))
    seq = Sequence(list(range(41)), BLOCK, sampling_params=SamplingParams())
    engine.add(seq)
    store_engine.withheld.on = True
    _await_store_lookup(offload, seq)
    engine.schedule()
    assert offload.get_num_new_matched_tokens(seq) == (40, True)
    scheduler_clock.now += 3.0
    future = Future()
    # A native renewal already running cannot be cancelled; its late result
    # must not transfer ownership of this aborted request to a worker.
    assert future.set_running_or_notify_cancel()
    monkeypatch.setattr(
        async_lookup_mod,
        "time",
        SimpleNamespace(monotonic=lambda: scheduler_clock.now),
    )
    offload._lookup_client.renew_executor.shutdown()
    offload._lookup_client.renew_executor = SimpleNamespace(
        submit=lambda fn, keys: future, shutdown=lambda: None
    )
    store_engine.withheld.on = False
    batch, _ = engine.schedule()
    sid = str(seq.id)
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert seq._counted_as_inflight_load
    assert sid in offload._lookup_client._renewals
    assert batch.connector_meta_output.requests == []
    assert sid not in offload._active_load_operations
    if expired:
        scheduler_clock.now += 1.01
    if dispatched:
        if not expired:
            future.set_result(5)
        [load] = offload.build_connector_meta().requests
        assert offload._active_load_operations[sid] == (seq, load.load_operation)

    assert engine.abort_request(seq.id)
    assert seq.status == SequenceStatus.FINISHED
    if dispatched:
        # Submitted DMA still owns the reservation until an exact terminal.
        assert seq._counted_as_inflight_load
        assert seq._awaiting_aborted_load_cleanup
        assert seq.block_table
        engine._update_from_kv_xfer_finished(
            KVConnectorOutput(failed_loading={load.load_operation})
        )
    if not future.done():
        future.set_result(5)
    assert offload.build_connector_meta().requests == []
    assert sid not in offload._reqs_need_recv
    assert sid not in offload._load_specs
    assert sid not in offload._lookup_client._renewals
    assert not seq._counted_as_inflight_load
    assert not seq.block_table
    assert engine._num_parked_remote_kv == 0
    assert sid not in offload._active_load_operations


def test_abort_with_flag_off_never_asks_the_connector_to_cancel_a_load(
    cluster, store_engine, monkeypatch
):
    engine, offload = store_engine.engine, store_engine.offload
    assert not offload.cancels_undispatched_loads
    monkeypatch.setattr(
        offload,
        "cancel_undispatched_load",
        lambda seq: pytest.fail("flag off: abort must not ask to cancel"),
    )
    _store_chunks(cluster, _hashes(40), range(5))
    seq = Sequence(list(range(41)), BLOCK, sampling_params=SamplingParams())
    engine.add(seq)
    _await_store_lookup(offload, seq)
    engine.schedule()
    seq._counted_as_inflight_load = True  # as parking leaves it
    assert engine.abort_request(seq.id)
    assert seq.status == SequenceStatus.FINISHED


@pytest.mark.parametrize(
    "meanwhile", ["nothing", "evicted", "store_error", "lookups_paused"]
)
def test_a_parked_request_is_woken_by_its_load_whatever_the_store_answers(
    cluster, scheduler_clock, store_engine, make_worker, meanwhile
):
    engine, offload = store_engine.engine, store_engine.offload
    seq, request = _park_after_a_wait_for_blocks(
        cluster, scheduler_clock, store_engine, meanwhile
    )
    worker, _ = make_worker(namespace=offload._namespace)
    worker._do_load_req(request)
    engine._update_from_kv_xfer_finished(worker.get_finished())
    batch, _ = engine.schedule()
    assert seq.status == SequenceStatus.RUNNING
    assert engine._num_parked_remote_kv == 0
    if meanwhile == "evicted":
        # The get missed chunk 3: prefilled from the start, and the prompt is
        # saved again once computed.
        assert batch.num_cached_tokens == [0]
        assert offload._save_tracker[str(seq.id)][1] == 0
    else:
        assert batch.num_cached_tokens == [40]


def test_an_aborted_parked_load_frees_its_blocks_when_it_reports(
    cluster, scheduler_clock, store_engine, make_worker
):
    engine, offload = store_engine.engine, store_engine.offload
    free = engine.block_manager.kv.num_free
    seq, request = _park_after_a_wait_for_blocks(
        cluster, scheduler_clock, store_engine, "evicted"
    )
    assert engine.abort_request(seq.id)
    assert seq.id in engine.deferred_free_blocks  # the worker may be writing
    worker, _ = make_worker(namespace=offload._namespace)
    worker._do_load_req(request)
    engine._update_from_kv_xfer_finished(worker.get_finished())
    assert seq.id not in engine.deferred_free_blocks
    assert engine.block_manager.kv.num_free == free
    assert engine._num_parked_remote_kv == 0
    assert not offload.has_pending_work()


def test_an_abort_after_preempt_waits_for_the_second_load(
    cluster, store_engine, make_worker
):
    # Restored, preempted, its HBM prefix evicted, parked for a second Store
    # load, then aborted before that load reports: the worker is still
    # writing into its blocks, whatever the first load left in its flags.
    engine, offload = store_engine.engine, store_engine.offload
    worker, _ = make_worker(namespace=offload._namespace)
    _store_chunks(cluster, _hashes(40), range(5))
    seq = Sequence(list(range(41)), BLOCK, sampling_params=SamplingParams())
    engine.add(seq)
    for load in (1, 2):
        _await_store_lookup(offload, seq)
        batch, _ = engine.schedule()
        [request] = [r for r in batch.connector_meta_output.requests if r.load_spec]
        assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
        if load == 2:
            break
        worker._do_load_req(request)
        engine._update_from_kv_xfer_finished(worker.get_finished())
        engine.schedule()  # the suffix
        assert seq.offload_loaded
        engine.running.remove(seq)
        assert engine.preempt(seq)
        engine.block_manager.clear_cache()
    free = engine.block_manager.kv.num_free
    assert engine.abort_request(seq.id)
    assert seq.id in engine.deferred_free_blocks
    assert engine.block_manager.kv.num_free == free
    worker._do_load_req(request)
    engine._update_from_kv_xfer_finished(worker.get_finished())
    assert seq.id not in engine.deferred_free_blocks
    assert engine._num_parked_remote_kv == 0


def test_a_loaded_prefix_is_published_and_the_suffix_hashes_onto_it(
    cluster, store_engine, make_worker, caplog
):
    engine, offload = store_engine.engine, store_engine.offload
    _store_chunks(cluster, _hashes(40), range(5))
    seq = Sequence(list(range(49)), BLOCK, sampling_params=SamplingParams())
    engine.add(seq)
    _await_store_lookup(offload, seq)
    batch, _ = engine.schedule()
    [request] = [r for r in batch.connector_meta_output.requests if r.load_spec]
    worker, _ = make_worker(namespace=offload._namespace)
    worker._do_load_req(request)
    engine._update_from_kv_xfer_finished(worker.get_finished())
    kv = engine.block_manager.kv
    with caplog.at_level(logging.ERROR, logger="atom"):
        batch, _ = engine.schedule()  # the suffix, [40, 49)
        assert batch.num_cached_tokens == [40]
        # Woken: the ten loaded blocks are indexed before any forward.
        assert all(kv.block(block).hash != -1 for block in seq.block_table[:10])
        engine.postprocess(
            [seq],
            ScheduledBatchOutput(
                req_ids=[seq.id],
                token_ids=[(7,)],
                num_rejected=None,
                num_bonus=None,
                draft_token_ids=None,
            ),
            batch=batch,
        )
    # The two blocks the suffix filled chain their hashes onto the loaded ones.
    assert all(kv.block(block).hash != -1 for block in seq.block_table[:12])
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR] == []
    # A later turn finds the prefix in HBM and loads nothing.
    again = Sequence(list(range(49)), BLOCK, sampling_params=SamplingParams())
    engine.add(again)
    # Arrival-time lookup is asynchronous; let its background query finish.
    _await_store_lookup(offload, again)
    batch, _ = engine.schedule()
    assert again.status == SequenceStatus.RUNNING
    assert [r for r in batch.connector_meta_output.requests if r.load_spec] == []
    assert again.num_cached_tokens >= 40


def test_dense_scheduler_load_request_is_unchanged(monkeypatch):
    monkeypatch.setattr(
        offcfg,
        "build_lmcache_config",
        lambda _config=None: SimpleNamespace(chunk_size=CHUNK),
    )
    monkeypatch.setattr(offcfg, "build_lmcache_metadata", lambda *_args: object())
    config = with_min_load(
        SimpleNamespace(
            kv_transfer_config={"kv_role": "kv_consumer"},
            kv_cache_block_size=BLOCK,
            decode_context_parallel_size=1,
            tensor_parallel_size=1,
        )
    )
    scheduler = DenseOffloadScheduler(config)
    seq = _seq(10, 40)
    _arm_load(scheduler, seq, hbm=8, lmc=32)
    [request] = scheduler.build_connector_meta().requests
    assert request.token_ids == list(range(32))
    assert request.chunk_hashes is None
    assert request.block_ids == seq.block_table


def test_scheduler_settings(cluster, monkeypatch):
    monkeypatch.delenv("OFFLOAD_MAX_PENDING_SAVES", raising=False)
    scheduler = MooncakeStoreOffloadScheduler(
        _config(extra=_extra(save_abandon_timeout_s=120))
    )
    assert scheduler.save_abandon_timeout_s() == 120.0
    assert scheduler._early_release and scheduler.chunk_size == CHUNK
    assert scheduler.max_pending_saves is None and scheduler._may_emit_save()
    # The environment bounds it too, as it does the other connectors; the
    # connector config still takes precedence.
    monkeypatch.setenv("OFFLOAD_MAX_PENDING_SAVES", "3")
    assert MooncakeStoreOffloadScheduler(_config()).max_pending_saves == 3
    extra = _extra()
    extra["max_pending_saves"] = 5
    assert MooncakeStoreOffloadScheduler(_config(extra=extra)).max_pending_saves == 5


def test_max_pending_saves_bounds_saves_in_flight(cluster):
    extra = _extra()
    extra["max_pending_saves"] = 1
    scheduler = MooncakeStoreOffloadScheduler(_config("kv_producer", extra=extra))
    assert scheduler.max_pending_saves == 1
    seqs = [_seq(20 + i, 16) for i in range(2)]
    for seq in seqs:
        scheduler.update_state_after_alloc(seq)
        seq.num_cached_tokens = 16
    assert len(scheduler.build_connector_meta().requests) == 1
    assert len(scheduler.build_connector_meta().requests) == 0
    [operation] = scheduler._save_inflight.values()
    scheduler.save_finished(operation)
    assert len(scheduler.build_connector_meta().requests) == 1


# --- worker: save -------------------------------------------------------------


def test_save_puts_every_chunk_tail_first_with_one_terminal(cluster, make_worker):
    worker, gpu = make_worker(save_slots=8)
    request = _save_req(11, 40)
    operation = request.save_operation
    worker._do_save_req(request, producer_event="fence")

    # 8 save slots: windows of a quarter, 2 chunks, highest first.
    assert gpu.calls == [("from", [24, 32]), ("from", [8, 16]), ("from", [0])]
    assert gpu.events == ["fence"] * 3
    objects = cluster.objects[MASTER]
    for index in range(5):
        expected = gpu.pattern(2 * index) + gpu.pattern(2 * index + 1)
        assert objects[_key(request.chunk_hashes, index)] == expected
    output = worker.get_finished()
    assert output.finished_saving == {operation}
    assert output.connector_completions == {
        _store(operation),
        _quiescent(operation),
        *(_safe(operation, index) for index in range(5)),
    }
    pool = worker._pool
    assert pool.quarantined("save") == 0 and len(pool.acquire("save", 2)) == 2


def test_every_stage_puts_a_chunk_in_the_same_group(cluster, make_worker):
    stages = [make_worker(rank=rank, world=2, save_slots=8)[0] for rank in range(2)]
    request = _save_req(51, 40)
    for stage in stages:
        stage._do_save_req(copy.deepcopy(request))
    groups = cluster.groups[MASTER]
    for index in range(5):
        digest = keys.chunk_digest(request.chunk_hashes, index)
        group = keys.chunk_group_id(NAMESPACE, digest)
        assert group == f"{NAMESPACE}/group/{digest.hex()}"
        for rank in range(2):
            assert (
                groups[_key(request.chunk_hashes, index, rank=rank, world=2)] == group
            )
    assert len(groups) == 10 and len(set(groups.values())) == 5


def test_save_skips_what_is_already_stored(cluster, make_worker):
    worker, gpu = make_worker()
    request = _save_req(12, 40, skip=16)
    worker._do_save_req(request)
    assert gpu.calls == [("from", [16, 24, 32])]
    assert len(cluster.objects[MASTER]) == 3
    assert _key(request.chunk_hashes, 1) not in cluster.objects[MASTER]

    done = _save_req(13, 16, skip=16)
    worker._do_save_req(done)
    assert gpu.calls[-1] == ("from", [16, 24, 32])  # nothing new read
    assert worker.get_finished().connector_completions >= {
        _store(done.save_operation),
        _quiescent(done.save_operation),
    }


def test_putting_an_existing_chunk_succeeds(cluster, make_worker):
    worker, _ = make_worker()
    first = _save_req(14, 16)
    worker._do_save_req(first)
    worker.get_finished()
    again = _save_req(15, 16, generation=1)
    worker._do_save_req(again)
    assert _store(again.save_operation) in worker.get_finished().connector_completions


def _counting_source_safe(worker, gpu):
    """Count every source-safe report of ``worker``, by chunk index."""
    reported = []
    report = worker._source_group_safe

    def counting(identity):
        [(start, _end)] = identity.ranges
        reported.append(start // CHUNK)
        report(identity)

    worker._source_group_safe = counting
    gpu.source_safe = counting
    return reported


def _puts(worker):
    return [call[1] for call in worker._client._store.calls if call[0] == "put"]


def test_a_save_of_chunks_all_held_reads_and_puts_nothing(cluster, make_worker):
    worker, gpu = make_worker(save_slots=8)
    worker._do_save_req(_save_req(31, 40))
    worker.get_finished()
    puts_before, packs_before = len(_puts(worker)), len(gpu.calls)
    reported = _counting_source_safe(worker, gpu)
    again = _save_req(32, 40, generation=1)
    worker._do_save_req(again)
    assert len(_puts(worker)) == puts_before
    assert len(gpu.calls) == packs_before
    assert sorted(reported) == list(range(5))
    operation = again.save_operation
    assert worker.get_finished().connector_completions == {
        _store(operation),
        _quiescent(operation),
        *(_safe(operation, index) for index in range(5)),
    }
    # One lookup per window: three windows of each save.
    assert worker._save_counts == {"lookups": 6, "put_chunks": 5, "held_chunks": 5}


def test_a_save_puts_only_the_chunks_the_store_lacks(cluster, make_worker):
    worker, gpu = make_worker(save_slots=8)
    request = _save_req(33, 48)
    hashes = request.chunk_hashes
    objects = cluster.objects.setdefault(MASTER, {})
    for index in (1, 3, 4):
        objects[_key(hashes, index)] = b"held" * (CHUNK_BYTES // 4)
    reported = _counting_source_safe(worker, gpu)
    worker._do_save_req(request)
    # Packed and put tail first, only the chunks missing, in runs, each in
    # its own chunk's group.
    assert gpu.calls == [("from", [40]), ("from", [16]), ("from", [0])]
    assert _puts(worker)[-3:] == [
        [_key(hashes, 5)],
        [_key(hashes, 2)],
        [_key(hashes, 0)],
    ]
    store = worker._client._store
    assert store.put_group_ids[-3:] == [
        [keys.chunk_group_id(NAMESPACE, keys.chunk_digest(hashes, index))]
        for index in (5, 2, 0)
    ]
    for index in (0, 2, 5):
        expected = gpu.pattern(2 * index) + gpu.pattern(2 * index + 1)
        assert objects[_key(hashes, index)] == expected
    for index in (1, 3, 4):
        assert objects[_key(hashes, index)] == b"held" * (CHUNK_BYTES // 4)
    assert sorted(reported) == list(range(6))
    operation = request.save_operation
    assert worker.get_finished().connector_completions == {
        _store(operation),
        _quiescent(operation),
        *(_safe(operation, index) for index in range(6)),
    }
    assert worker._save_counts == {"lookups": 3, "put_chunks": 3, "held_chunks": 3}
    assert worker._pool.quarantined("save") == 0


def test_a_failed_lookup_puts_the_whole_save(cluster, make_worker, caplog):
    worker, _ = make_worker(save_slots=8)
    worker._do_save_req(_save_req(34, 40))
    worker.get_finished()
    worker._client._store.raise_on = "exists"
    again = _save_req(35, 40, generation=1)
    with caplog.at_level(logging.WARNING, logger="atom"):
        worker._do_save_req(again)
    worker._client._store.raise_on = None
    assert "lookup failed" in caplog.text
    assert [len(batch) for batch in _puts(worker)[-3:]] == [2, 2, 1]
    assert _store(again.save_operation) in worker.get_finished().connector_completions
    assert worker._save_counts["put_chunks"] == 10
    assert worker._save_counts["held_chunks"] == 0


def test_a_chunk_the_lookup_has_no_answer_for_is_put(cluster, make_worker):
    worker, gpu = make_worker(save_slots=8)
    request = _save_req(36, 16)
    hashes = request.chunk_hashes
    objects = cluster.objects.setdefault(MASTER, {})
    objects[_key(hashes, 0)] = b"held" * (CHUNK_BYTES // 4)
    objects[_key(hashes, 1)] = b"held" * (CHUNK_BYTES // 4)
    # A master error for chunk 1 is not a hit: it is put as without a lookup,
    # and Mooncake keeps the bytes it holds.
    worker._client._store.exist_codes[_key(hashes, 1)] = store_client.RPC_FAIL
    worker._do_save_req(request)
    assert _puts(worker) == [[_key(hashes, 1)]]
    assert gpu.calls == [("from", [8])]
    assert _store(request.save_operation) in worker.get_finished().connector_completions


def test_a_failed_put_after_held_chunks_reports_each_chunk_once(
    cluster, make_worker, save_mode
):
    worker, gpu = make_worker(save_slots=8)
    request = _save_req(37, 48)
    hashes = request.chunk_hashes
    objects = cluster.objects.setdefault(MASTER, {})
    for index in (4, 5):
        objects[_key(hashes, index)] = b"held" * (CHUNK_BYTES // 4)
    worker._client._store.put_codes[_key(hashes, 3)] = store_client.NO_AVAILABLE_HANDLE
    reported = _counting_source_safe(worker, gpu)
    store = cluster.store_of(MASTER)
    asked_before = sum(1 for call in store.calls if call[0] == "exists")
    worker._do_save_req(request)
    asked = sum(1 for call in store.calls if call[0] == "exists") - asked_before
    # Chunks 4-5 held, 2-3 read and put (3 refused), 0-1 not put (and on the
    # serial path never read): each source-safe once, so every PP stage
    # reports the same set.
    assert sorted(reported) == list(range(6))
    operation = request.save_operation
    assert worker.get_finished().connector_completions == {
        _store(operation, False),
        _quiescent(operation),
        *(_safe(operation, index) for index in range(6)),
    }
    # The lookahead queues the lowest window's lookup before the refused put
    # returns, so the store gets that lookup; the save counts that window only
    # if it gets there before it sees the failure.
    if save_mode == "serial":
        assert asked == 2 and worker._save_counts["lookups"] == 2
    else:
        assert asked == 3 and worker._save_counts["lookups"] in (2, 3)
    assert worker._save_counts["put_chunks"] == 2
    assert worker._save_counts["held_chunks"] == 2
    assert worker._pool.quarantined("save") == 0


def test_held_runs_split_a_window_highest_first():
    runs = store_worker_mod._held_runs(range(4, 9), [True, False, False, True, True])
    assert runs == [(range(7, 9), True), (range(5, 7), False), (range(4, 5), True)]
    assert store_worker_mod._held_runs(range(2, 3), [False]) == [(range(2, 3), False)]


def test_the_save_profile_counts_windows_and_segments_apart(
    cluster, make_worker, monkeypatch, caplog
):
    worker, _ = make_worker(save_slots=8)
    request = _save_req(38, 48)
    hashes = request.chunk_hashes
    objects = cluster.objects.setdefault(MASTER, {})
    for index in (1, 3, 4):
        objects[_key(hashes, index)] = b"held" * (CHUNK_BYTES // 4)
    monkeypatch.setattr(worker, "_profile_enabled", lambda: True)
    worker._next_stats_log_at = 0.0
    with caplog.at_level(logging.INFO, logger="atom"):
        worker._do_save_req(request)
    [profile] = [
        r.getMessage() for r in caplog.records if "SAVE-PROF" in r.getMessage()
    ]
    # Three windows of two chunks, each looked up once; three runs put.
    for field in (
        "chunks=6 ",
        "held_chunks=3 ",
        "put_chunks=3 ",
        "windows=3 ",
        "segments=3 ",
        "in_place_segments=0 ",
        # Only the chunks it put, not the held ones.
        f"put_bytes={3 * CHUNK_BYTES} ",
        "status=ok",
    ):
        assert field in profile, field
    [stats] = [
        r.getMessage() for r in caplog.records if "STORE-STATS" in r.getMessage()
    ]
    assert (
        f"save_exists=3 save_put_chunks=3 save_held_chunks=3 "
        f"save_held_bytes={3 * CHUNK_BYTES} "
    ) in stats


def test_put_failure_is_quiescent_and_reports_every_chunk(cluster, make_worker):
    worker, gpu = make_worker(save_slots=8)
    request = _save_req(16, 40)
    operation = request.save_operation
    worker._client._store.put_codes[_key(request.chunk_hashes, 3)] = (
        store_client.NO_AVAILABLE_HANDLE
    )
    worker._do_save_req(request)

    assert gpu.calls == [("from", [24, 32])]  # the first window failed: stop
    output = worker.get_finished()
    assert output.finished_saving == {operation}
    # Chunks 3-4 were read (their copies fenced); 0-2 never will be. Both are
    # source-safe, so every PP stage reports the same per-chunk set.
    assert output.connector_completions == {
        _store(operation, False),
        _quiescent(operation),
        *(_safe(operation, index) for index in range(5)),
    }
    assert worker._pool.quarantined("save") == 0  # no transfer left behind


def test_an_early_put_transfer_failure_quarantines_its_slot(cluster, make_worker):
    worker, _ = make_worker(save_slots=8)
    request = _save_req(17, 16)
    worker._client._store.put_codes[_key(request.chunk_hashes, 1)] = (
        store_client.TRANSFER_FAIL
    )
    worker._do_save_req(request)
    assert worker._pool.quarantined("save") == 1
    assert worker._store_distrusted is not None
    assert _store(request.save_operation, False) in (
        worker.get_finished().connector_completions
    )


def test_a_put_the_batch_wait_gave_up_on_quarantines_only_its_slot(
    cluster, make_worker, slow_calls
):
    worker, _ = make_worker(save_slots=8)
    request = _save_req(17, 16)
    worker._client._store.put_codes[_key(request.chunk_hashes, 1)] = (
        store_client.TRANSFER_FAIL
    )
    worker._do_save_req(request)
    pool = worker._pool
    # The chunk that went through settled; the one whose RDMA read of the slot
    # may still be posted is out of use for good.
    assert (pool.quarantined("save"), pool.usable("save")) == (1, 7)
    assert _store(request.save_operation, False) in (
        worker.get_finished().connector_completions
    )


def test_a_put_that_raises_quarantines_its_window(cluster, make_worker):
    worker, _ = make_worker(save_slots=8)
    worker._client._store.raise_on = "put"
    request = _save_req(18, 16)
    worker._do_save_req(request)
    pool = worker._pool
    assert (pool.quarantined("save"), pool.usable("save")) == (2, 6)
    output = worker.get_finished()
    assert output.connector_completions >= {
        _store(request.save_operation, False),
        _quiescent(request.save_operation),
    }
    # The rest of the region still saves.
    worker._client._store.raise_on = None
    later = _save_req(19, 16, generation=1)
    worker._do_save_req(later)
    assert _store(later.save_operation) in worker.get_finished().connector_completions


@pytest.mark.parametrize(
    ("put", "distrusted"),
    [
        # Mooncake gave up after its batch wait, with the write still posted.
        ("batch_wait", True),
        ("raised", True),
        ("early_transfer_failure", True),
        # A placement refusal occurs before payload submission.
        ("settled", False),
    ],
)
def test_a_put_that_may_still_write_stops_every_later_load(
    cluster, make_worker, monkeypatch, caplog, put, distrusted
):
    worker, _ = make_worker()
    stored = _save_req(50, 16)
    worker._do_save_req(stored)
    store = worker._client._store
    failing = [_save_req(51, 16, offset=100), _save_req(52, 16, offset=200)]
    if put == "raised":
        store.raise_on = "put"
    for request in failing:
        store.put_codes[_key(request.chunk_hashes, 1)] = (
            store_client.NO_AVAILABLE_HANDLE
            if put == "settled"
            else store_client.TRANSFER_FAIL
        )
    if put == "batch_wait":
        monkeypatch.setattr(
            store_client.CallClock, "seconds", lambda _self: store_client.BATCH_WAIT_S
        )
    with caplog.at_level(logging.ERROR, logger="atom"):
        for request in failing:
            worker._do_save_req(request)
    store.raise_on = None
    worker.get_finished()
    # Saves go on either way.
    later = _save_req(53, 16, offset=300)
    worker._do_save_req(later)
    assert _store(later.save_operation) in worker.get_finished().connector_completions

    gets = [call for call in store.calls if call[0] == "get"]
    load = _load_req(50, hbm=0, lmc=16, block_ids=[8, 9, 10, 11])
    worker._do_load_req(load)
    output = worker.get_finished()
    if distrusted:
        # The revoked memory may hold a late write: no get, the request prefills.
        assert output.failed_loading == {load.load_operation}
        assert [call for call in store.calls if call[0] == "get"] == gets
        [error] = [r for r in caplog.records if r.levelno >= logging.ERROR]
        assert "loads nothing more from the Store" in error.getMessage()
    else:
        assert output.finished_loading == {load.load_operation}
        assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []


def test_a_put_refused_before_mooncake_has_it_fails_only_its_save(
    cluster, make_worker, monkeypatch, caplog
):
    worker, _ = make_worker(save_slots=8)
    stored = _save_req(54, 16)
    worker._do_save_req(stored)
    worker.get_finished()

    def no_group_ids(group_ids):
        raise AttributeError("ReplicateConfig has no attribute 'group_ids'")

    # A binding that cannot group keys refuses the put before posting it.
    monkeypatch.setattr(store_client, "_new_replicate_config", no_group_ids)
    refused = _save_req(55, 16, offset=100)
    with caplog.at_level(logging.WARNING, logger="atom"):
        worker._do_save_req(refused)
    assert "put_refused" in caplog.text
    # Its slots go back and the Store stays trusted: nothing was posted.
    assert worker._pool.quarantined("save") == 0
    assert worker._store_distrusted is None
    assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []
    operation = refused.save_operation
    assert worker.get_finished().connector_completions == {
        _store(operation, False),
        _quiescent(operation),
        _safe(operation, 0),
        _safe(operation, 1),
    }
    load = _load_req(54, hbm=0, lmc=16, block_ids=[8, 9, 10, 11])
    worker._do_load_req(load)
    assert worker.get_finished().finished_loading == {load.load_operation}


def test_a_get_refused_before_mooncake_has_it_frees_its_slots(
    cluster, make_worker, monkeypatch
):
    worker, _ = make_worker(load_slots=8)
    worker._do_save_req(_save_req(56, 16))
    worker.get_finished()
    store = worker._client._store

    def refused(keys):
        raise store_client.CallRefused("Mooncake Store batch keys must be unique")

    monkeypatch.setattr(worker._client, "_check_unique", refused)
    request = _load_req(56, hbm=0, lmc=16, block_ids=list(range(4)))
    worker._do_load_req(request)
    assert [call for call in store.calls if call[0] == "get"] == []
    assert worker._pool.quarantined("load") == 0
    assert worker.get_finished().failed_loading == {request.load_operation}


@pytest.mark.parametrize("put", ["batch_wait", "raised"])
def test_a_put_that_may_still_write_marks_the_store_for_every_client(
    cluster, make_worker, monkeypatch, caplog, put
):
    # Another engine's worker on the same Store, which stored a prefix.
    other, _ = make_worker()
    other._do_save_req(_save_req(60, 16))
    other.get_finished()
    worker, _ = make_worker()
    store = worker._client._store
    failing = _save_req(61, 16, offset=100)
    if put == "raised":
        store.raise_on = "put"
    else:
        store.put_codes[_key(failing.chunk_hashes, 1)] = store_client.TRANSFER_FAIL
        monkeypatch.setattr(
            store_client.CallClock, "seconds", lambda _self: store_client.BATCH_WAIT_S
        )
    worker._do_save_req(failing)
    store.raise_on = None
    # The marker: hard-pinned, a replica asked on every segment, and made by
    # the master alone, with no transfer the stalled fabric would carry.
    marker = cluster.markers[MASTER][keys.STORE_TAINT_KEY]
    assert marker.with_hard_pin and marker.replica_num == taint_mod.MARKER_REPLICAS
    assert worker._taint_marker.placed
    assert not any(
        call[0] == "put" and keys.STORE_TAINT_KEY in call[1] for call in store.calls
    )
    # The other worker finds it before its next get, and loads nothing.
    other_store = other._client._store
    gets = [call for call in other_store.calls if call[0] == "get"]
    load = _load_req(60, hbm=0, lmc=16, block_ids=[8, 9, 10, 11])
    with caplog.at_level(logging.ERROR, logger="atom"):
        other._do_load_req(load)
    assert other.get_finished().failed_loading == {load.load_operation}
    assert [call for call in other_store.calls if call[0] == "get"] == gets
    assert f"carries the taint marker {keys.STORE_TAINT_KEY}" in caplog.text
    # For good: the marker going does not bring the Store's memory back.
    del cluster.objects[MASTER][keys.STORE_TAINT_KEY]
    again = _load_req(60, hbm=0, lmc=16, block_ids=[8, 9, 10, 11], generation=1)
    other._do_load_req(again)
    assert other.get_finished().failed_loading == {again.load_operation}


def test_a_marker_the_store_refuses_is_placed_again_until_it_lands(
    cluster, make_worker, monkeypatch, slow_calls
):
    monkeypatch.setattr(taint_mod, "_RETRY_BASE_S", 0.01)
    worker, _ = make_worker()
    store = worker._client._store
    store.session_codes[keys.STORE_TAINT_KEY] = store_client.NO_AVAILABLE_HANDLE
    failing = _save_req(62, 16)
    store.put_codes[_key(failing.chunk_hashes, 1)] = store_client.TRANSFER_FAIL
    worker._do_save_req(failing)
    assert keys.STORE_TAINT_KEY not in cluster.objects[MASTER]
    # This worker loads nothing meanwhile.
    worker._do_save_req(_save_req(63, 16, offset=100))
    load = _load_req(63, hbm=0, lmc=16, block_ids=[8, 9, 10, 11])
    worker._do_load_req(load)
    assert load.load_operation in worker.get_finished().failed_loading
    # It keeps trying until the Store takes the marker.
    del store.session_codes[keys.STORE_TAINT_KEY]
    deadline = time.monotonic() + 30
    while not worker._taint_marker.placed and time.monotonic() < deadline:
        time.sleep(0.01)
    assert keys.STORE_TAINT_KEY in cluster.objects[MASTER]
    assert worker._taint_marker.placed


def test_a_load_that_cannot_look_for_the_marker_gets_nothing(cluster, make_worker):
    worker, _ = make_worker()
    worker._do_save_req(_save_req(64, 16))
    worker.get_finished()
    store = worker._client._store
    store.exist_codes[keys.STORE_TAINT_KEY] = store_client.RPC_FAIL
    load = _load_req(64, hbm=0, lmc=16, block_ids=[8, 9, 10, 11])
    worker._do_load_req(load)
    assert worker.get_finished().failed_loading == {load.load_operation}
    assert not any(call[0] == "get" for call in store.calls)
    # That refuses the one load: the next look is answered, and every load
    # looks again rather than trust an earlier answer.
    del store.exist_codes[keys.STORE_TAINT_KEY]
    for generation in (1, 2):
        again = _load_req(
            64, hbm=0, lmc=16, block_ids=[8, 9, 10, 11], generation=generation
        )
        worker._do_load_req(again)
        assert worker.get_finished().finished_loading == {again.load_operation}
    looks = [
        c for c in store.calls if c[0] == "exists" and c[1] == [keys.STORE_TAINT_KEY]
    ]
    # The refused load's one, and one before and one after each other's get.
    assert len(looks) == 1 + 2 * 2


def test_a_load_right_after_another_client_marked_the_store_gets_nothing(
    cluster, make_worker
):
    # A look kept for a second let a get through a moment after another
    # client's mark landed; the get could then install the object the
    # abandoned write corrupted.
    worker, _ = make_worker()
    worker._do_save_req(_save_req(64, 16))
    worker.get_finished()
    load = _load_req(64, hbm=0, lmc=16, block_ids=[8, 9, 10, 11])
    worker._do_load_req(load)
    assert worker.get_finished().finished_loading == {load.load_operation}
    store = worker._client._store
    gets = sum(call[0] == "get" for call in store.calls)
    cluster.exist_codes[keys.STORE_TAINT_KEY] = 1  # another client's mark
    again = _load_req(64, hbm=0, lmc=16, block_ids=[8, 9, 10, 11], generation=1)
    worker._do_load_req(again)
    assert worker.get_finished().failed_loading == {again.load_operation}
    assert sum(call[0] == "get" for call in store.calls) == gets


def test_a_load_whose_get_ran_while_the_store_was_marked_fails(cluster, make_worker):
    # The look before a get cannot see a mark placed while the get runs, and
    # that get may have read an object the abandoned write corrupted: the load
    # looks again after its last get, and fails if the mark is there.
    worker, _ = make_worker()
    worker._do_save_req(_save_req(64, 16))
    worker.get_finished()
    store = worker._client._store
    get = store.batch_get_into

    def get_while_another_client_marks(names, ptrs, sizes):
        cluster.exist_codes[keys.STORE_TAINT_KEY] = 1
        return get(names, ptrs, sizes)

    store.batch_get_into = get_while_another_client_marks
    # Two chunks, one window: one get, looked for before it and after it.
    load = _load_req(64, hbm=0, lmc=16, block_ids=[8, 9, 10, 11])
    worker._do_load_req(load)
    assert sum(call[0] == "get" for call in store.calls) == 1
    assert worker.get_finished().failed_loading == {load.load_operation}


def test_a_region_with_no_usable_slot_fails_saves_at_once(cluster, make_worker):
    worker, gpu = make_worker(save_slots=2)
    worker._pool.quarantine(worker._pool.acquire("save", 2))
    request = _save_req(19, 16)
    worker._do_save_req(request)
    assert gpu.calls == []
    # Nothing was read, so the failure is quiescent and every chunk safe.
    assert worker.get_finished().connector_completions == {
        _store(request.save_operation, False),
        _quiescent(request.save_operation),
        _safe(request.save_operation, 0),
        _safe(request.save_operation, 1),
    }


def test_gpu_copy_failure_claims_nothing(cluster, make_worker):
    worker, gpu = make_worker(save_slots=2)
    gpu.fail_from = True
    request = _save_req(20, 16)
    worker._guard("save", worker._do_save_req, request, producer_event=None)
    output = worker.get_finished()
    assert output.finished_saving == {request.save_operation}
    # A failed copy may still be reading: no quiescent claim, no source-safe.
    assert output.connector_completions == {_store(request.save_operation, False)}
    # The device fenced (a CPU no-op here), so the slots are reusable.
    assert worker._pool.quarantined("save") == 0
    assert len(worker._pool.acquire("save", 2)) == 2


def test_gpu_copy_failure_without_a_fence_retires_its_slots(
    cluster, make_worker, monkeypatch
):
    worker, gpu = make_worker(save_slots=8)
    gpu.fail_from = True

    def no_fence(_device):
        raise RuntimeError("sticky HIP error")

    monkeypatch.setattr(store_worker_mod, "_synchronize", no_fence)
    worker._guard("save", worker._do_save_req, _save_req(21, 16))
    # A copy that may still run has no time bound: out of use for good.
    assert worker._pool.quarantined("save") == 2


def test_a_save_queued_past_its_deadline_reads_nothing(cluster, make_worker):
    worker, gpu = make_worker()
    request = _save_req(22, 24)
    request._kv_store_dispatched_at = time.monotonic() - 10_000
    worker._do_save_req(request)
    assert gpu.calls == []
    assert cluster.objects.get(MASTER, {}) == {}
    operation = request.save_operation
    assert worker.get_finished().connector_completions == {
        _store(operation, False),
        _quiescent(operation),
        *(_safe(operation, index) for index in range(3)),
    }
    # The deadline leaves a margin inside the scheduler's reclaim window.
    assert worker._source_read_window_s == 240.0


@pytest.mark.parametrize(("runs_after_s", "stored"), [(7.5, True), (8.5, False)])
def test_a_saves_deadline_counts_from_its_dispatch_not_its_receipt(
    cluster, make_worker, monkeypatch, runs_after_s, stored
):
    clock = SimpleNamespace(monotonic=5000.0)
    # No wall clock: the worker reads none, so no step of it moves a deadline.
    monkeypatch.setattr(
        store_worker_mod,
        "time",
        SimpleNamespace(
            monotonic=lambda: clock.monotonic, perf_counter=time.perf_counter
        ),
    )
    # Enqueue nothing: the test runs the save when its thread would get to it.
    monkeypatch.setattr(DenseOffloadConnector, "start_load_kv", lambda *_: None)
    worker, gpu = make_worker(config=_config(extra=_extra(save_abandon_timeout_s=10)))
    # The scheduler may reclaim the source 10 s after the dispatch.
    assert worker._source_read_window_s == 8.0
    request = _save_req(26, 24)
    # Stamped by the scheduler on the CLOCK_MONOTONIC this boot shares.
    request.dispatched_at = clock.monotonic
    request.dispatch_clock = scheduler_mod.monotonic_clock_id()
    # A downstream PP stage receives it 3 s later, after the forwards queued
    # ahead of it.
    clock.monotonic += 3.0
    metadata = LMCacheOffloadMetadata()
    metadata.add_request(request)
    worker.start_load_kv(metadata)
    assert request._kv_store_dispatched_at == clock.monotonic - 3.0
    clock.monotonic += runs_after_s - 3.0
    worker._do_save_req(request)
    operation = request.save_operation
    completions = worker.get_finished().connector_completions
    if stored:
        assert len(cluster.objects[MASTER]) == 3
        assert _store(operation) in completions
    else:
        # Past the window counted from the dispatch, though not from receipt.
        assert gpu.calls == [] and cluster.objects.get(MASTER, {}) == {}
        assert completions == {
            _store(operation, False),
            _quiescent(operation),
            *(_safe(operation, index) for index in range(3)),
        }


@pytest.mark.parametrize(
    ("dispatch_clock", "own_clock"),
    [
        ("another-host", "this-host"),  # another host's CLOCK_MONOTONIC
        (None, "this-host"),  # a stamp that names no clock
    ],
)
def test_a_save_stamped_on_a_clock_the_worker_cannot_place_reads_nothing(
    cluster, make_worker, monkeypatch, dispatch_clock, own_clock
):
    monkeypatch.setattr(store_worker_mod, "monotonic_clock_id", lambda: own_clock)
    # Enqueue nothing: the test runs the save when its thread would get to it.
    monkeypatch.setattr(DenseOffloadConnector, "start_load_kv", lambda *_: None)
    worker, gpu = make_worker()
    request = _save_req(27, 24)
    # Read off another clock, a stamp can look as young as it likes.
    request.dispatched_at = time.monotonic() + 1e6
    request.dispatch_clock = dispatch_clock
    metadata = LMCacheOffloadMetadata()
    metadata.add_request(request)
    worker.start_load_kv(metadata)
    worker._do_save_req(request)
    assert gpu.calls == [] and cluster.objects.get(MASTER, {}) == {}
    operation = request.save_operation
    assert worker.get_finished().connector_completions == {
        _store(operation, False),
        _quiescent(operation),
        *(_safe(operation, index) for index in range(3)),
    }


@pytest.mark.parametrize("side", ["scheduler", "worker"])
def test_neither_side_starts_where_the_boot_is_unnamed(
    cluster, monkeypatch, tmp_path, side
):
    # A save's stamp is read on the clock it names: without a boot ID every
    # save would read nothing, so neither half starts.
    monkeypatch.setattr(store_scheduler_mod, "_BOOT_ID_PATH", str(tmp_path / "missing"))
    scheduler_mod.monotonic_clock_id.cache_clear()
    try:
        build = (
            MooncakeStoreOffloadScheduler
            if side == "scheduler"
            else MooncakeStoreOffloadConnector
        )
        with pytest.raises(RuntimeError, match="cannot read the boot ID"):
            build(_config())
    finally:
        monkeypatch.undo()
        scheduler_mod.monotonic_clock_id.cache_clear()
    assert scheduler_mod.monotonic_clock_id() is not None


def test_a_late_exception_still_leaves_exactly_one_terminal(
    cluster, make_worker, monkeypatch
):
    worker, _ = make_worker()

    def broken_stats():
        raise RuntimeError("logging broke")

    monkeypatch.setattr(worker, "_maybe_log_store_stats", broken_stats)
    save = _save_req(25, 16)
    worker._guard("save", worker._do_save_req, save)
    completions = worker.get_finished().connector_completions
    stores = [c for c in completions if c.channel == DENSE_PAGE_STORE_CHANNEL]
    assert stores == [_store(save.save_operation, False)]

    load = _load_req(25, hbm=0, lmc=16, block_ids=list(range(4)))
    worker._guard("load", worker._do_load_req, load)
    output = worker.get_finished()
    assert output.failed_loading == {load.load_operation}
    assert output.finished_loading == set()


def test_start_load_kv_stamps_saves_and_shares_one_fence(
    cluster, make_worker, monkeypatch
):
    events = []

    class Event:
        def __init__(self):
            events.append(self)

        def record(self, _stream):
            pass

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "current_stream", object)
    worker, gpu = make_worker()
    metadata = LMCacheOffloadMetadata()
    metadata.add_request(_save_req(23, 16))
    metadata.add_request(_save_req(24, 16, offset=100, block_ids=[8, 9, 10, 11]))
    before = time.monotonic()
    worker.start_load_kv(metadata)
    worker._save_executor.shutdown(wait=True)
    # No dispatch time: the deadline counts from receipt.
    assert all(r._kv_store_dispatched_at >= before for r in metadata.requests)
    assert len(events) == 1 and gpu.events == [events[0], events[0]]
    output = worker.get_finished()
    assert output.finished_saving == {r.save_operation for r in metadata.requests}
    assert len(cluster.objects[MASTER]) == 4


# --- worker: load ------------------------------------------------------------


def test_load_round_trips_into_other_blocks(cluster, make_worker):
    worker, gpu = make_worker(load_slots=8)
    worker._do_save_req(_save_req(30, 40))
    worker.get_finished()
    destination = list(range(100, 110))
    request = _load_req(30, hbm=0, lmc=40, block_ids=destination)
    worker._do_load_req(request)

    # 8 load slots: windows of a quarter, 2 chunks, lowest first.
    assert gpu.calls[-3:] == [("to", [0, 8]), ("to", [16, 24]), ("to", [32])]
    assert [gpu.kv[block] for block in destination] == [
        gpu.pattern(block) for block in range(10)
    ]
    output = worker.get_finished()
    assert output.finished_loading == {request.load_operation}
    assert output.failed_loading == set()
    assert worker._pool.quarantined("load") == 0


def test_load_starts_at_the_hbm_frontier_and_honours_the_transfer_end(
    cluster, make_worker
):
    worker, gpu = make_worker()
    worker._do_save_req(_save_req(31, 40))
    request = _load_req(31, hbm=16, lmc=32, end=40, block_ids=list(range(50, 60)))
    worker._do_load_req(request)
    assert gpu.calls[-1] == ("to", [16, 24, 32])
    [get] = [call for call in worker._client._store.calls if call[0] == "get"]
    assert get[1] == [_key(request.chunk_hashes, i) for i in (2, 3, 4)]
    assert worker.get_finished().finished_loading == {request.load_operation}


def test_load_with_nothing_to_load_is_done(cluster, make_worker):
    worker, gpu = make_worker()
    request = _load_req(32, hbm=16, lmc=16, block_ids=[0, 1, 2, 3])
    worker._do_load_req(request)
    assert gpu.calls == [] and worker._client._store.calls == [
        call for call in worker._client._store.calls if call[0] == "register"
    ]
    assert worker.get_finished().finished_loading == {request.load_operation}


@pytest.mark.parametrize(
    ("hbm", "lmc", "end", "num_tokens"),
    [
        (4, 24, None, None),  # HBM prefix not on a chunk
        (0, 24, 20, 24),  # transfer end short of the hit
        (0, 24, None, 16),  # too few digests
    ],
)
def test_load_refuses_requests_it_cannot_serve(
    cluster, make_worker, hbm, lmc, end, num_tokens
):
    worker, gpu = make_worker()
    request = _load_req(
        33, hbm=hbm, lmc=lmc, end=end, block_ids=list(range(8)), num_tokens=num_tokens
    )
    worker._do_load_req(request)
    assert gpu.calls == []
    output = worker.get_finished()
    assert output.failed_loading == {request.load_operation}
    assert worker.take_load_error_blocks() == set(range(hbm // BLOCK, lmc // BLOCK))


def test_load_miss_fails_all_or_nothing(cluster, make_worker):
    worker, gpu = make_worker(load_slots=8)
    worker._do_save_req(_save_req(34, 40))
    request = _load_req(34, hbm=8, lmc=40, block_ids=list(range(100, 110)))
    del cluster.objects[MASTER][_key(request.chunk_hashes, 3)]  # evicted
    worker._do_load_req(request)
    # The first window landed; the second missed, so the load fails whole.
    assert gpu.calls[-1] == ("to", [8, 16])
    output = worker.get_finished()
    assert output.failed_loading == {request.load_operation}
    assert output.finished_loading == set()
    assert worker.take_load_error_blocks() == set(range(102, 110))
    assert worker._pool.quarantined("load") == 0


def test_load_of_another_layout_fails(cluster, make_worker):
    worker, gpu = make_worker()
    request = _load_req(35, hbm=0, lmc=16, block_ids=list(range(4)))
    objects = cluster.objects.setdefault(MASTER, {})
    objects[_key(request.chunk_hashes, 0)] = bytes(CHUNK_BYTES)
    objects[_key(request.chunk_hashes, 1)] = bytes(CHUNK_BYTES - 8)  # foreign size
    worker._do_load_req(request)
    assert gpu.calls == []
    assert worker.get_finished().failed_loading == {request.load_operation}


class _Pusher:
    """Stands in for `PPKVStatusPusher`: what a stage's threads sent the PP head."""

    def __init__(self, takes=True):
        self.takes = takes  # False: the head's pipe is full
        self.sent = []

    def try_send(self, output):
        if self.takes:
            self.sent.append(output)
        return self.takes

    def close(self):
        pass


def test_a_pushed_load_terminal_is_not_reported_again(cluster, make_worker):
    """A pushed terminal reached the head: the stage's poll must not report it again."""
    worker, gpu = make_worker(load_slots=8)
    worker._do_save_req(_save_req(36, 40))
    worker.get_finished()
    worker._terminal_pusher = pusher = _Pusher()
    request = _load_req(36, hbm=0, lmc=40, block_ids=list(range(100, 110)))
    worker._do_load_req(request)
    assert [gpu.kv[block] for block in range(100, 110)] == [
        gpu.pattern(block) for block in range(10)
    ]
    assert [o.finished_loading for o in pusher.sent] == [{request.load_operation}]
    assert [o.failed_loading for o in pusher.sent] == [set()]
    output = worker.get_finished()
    assert output.finished_loading == set() and output.failed_loading == set()


@pytest.mark.parametrize("refused", [True, False])
def test_a_pushed_load_failure_keeps_its_error_blocks(cluster, make_worker, refused):
    worker, _ = make_worker(load_slots=8)
    if refused:  # HBM prefix not on a chunk: refused before any get
        request = _load_req(37, hbm=4, lmc=24, block_ids=list(range(8)))
        unfilled = set(range(1, 6))
    else:  # a miss: the load fails whole
        worker._do_save_req(_save_req(37, 40))
        request = _load_req(37, hbm=8, lmc=40, block_ids=list(range(100, 110)))
        del cluster.objects[MASTER][_key(request.chunk_hashes, 3)]
        unfilled = set(range(102, 110))
    worker.get_finished()
    worker._terminal_pusher = pusher = _Pusher()
    worker._do_load_req(request)
    assert [o.failed_loading for o in pusher.sent] == [{request.load_operation}]
    assert [o.finished_loading for o in pusher.sent] == [set()]
    assert worker.get_finished().failed_loading == set()
    assert worker.take_load_error_blocks() == unfilled


def test_a_load_with_nothing_to_load_is_pushed_too(cluster, make_worker):
    worker, _ = make_worker()
    worker._terminal_pusher = pusher = _Pusher()
    request = _load_req(38, hbm=16, lmc=16, block_ids=[0, 1, 2, 3])
    worker._do_load_req(request)
    assert [o.finished_loading for o in pusher.sent] == [{request.load_operation}]
    assert worker.get_finished().finished_loading == set()


def test_save_reports_go_to_the_pp_head_where_stages_push(cluster, make_worker):
    worker, _ = make_worker(save_slots=8)
    worker._terminal_pusher = pusher = _Pusher()
    request = _save_req(85, 16)
    worker._do_save_req(request)
    pushed = set().union(*(o.finished_saving for o in pusher.sent))
    assert pushed == {request.save_operation}
    channels = set().union(*(o.connector_completions for o in pusher.sent))
    assert _store(request.save_operation) in channels
    output = worker.get_finished()  # not reported a second time
    assert output.finished_saving == set() and not output.connector_completions


def test_a_window_of_chunks_goes_to_the_head_as_one_report(
    cluster, make_in_place_worker
):
    """Each pushed report is a message the head unpickles and aggregates on its
    scheduler thread: a window's chunks go together, not one a chunk."""
    worker, _gpu, _codec, _stream = make_in_place_worker(save_slots=8)
    worker._terminal_pusher = pusher = _Pusher()
    request = _save_req(87, 40)  # windows of two chunks: 3-4, 1-2, 0
    operation = request.save_operation
    worker._do_save_req(request)
    safe = [
        {
            c
            for c in o.connector_completions
            if c.channel == DENSE_PAGE_SOURCE_SAFE_CHANNEL
        }
        for o in pusher.sent
    ]
    assert safe == [
        {_safe(operation, 3), _safe(operation, 4)},
        {_safe(operation, 1), _safe(operation, 2)},
        {_safe(operation, 0)},
        set(),
    ]
    assert pusher.sent[-1].finished_saving == {operation}
    assert pusher.sent[-1].connector_completions == {
        _store(operation),
        _quiescent(operation),
    }


def test_a_failure_and_its_unread_chunks_are_one_report(
    cluster, make_worker, save_mode
):
    worker, _ = make_worker(save_slots=8)
    worker._terminal_pusher = pusher = _Pusher()
    request = _save_req(88, 24)  # windows of two chunks: 1-2, then 0
    operation = request.save_operation
    store = cluster.store_of(MASTER)
    store.put_codes[_key(request.chunk_hashes, 2)] = store_client.NO_AVAILABLE_HANDLE
    worker._do_save_req(request)
    [report] = [o for o in pusher.sent if o.finished_saving]
    # The failure, its quiescent claim and the chunks it never read go to the
    # head together, none trailing another; the chunks it read were reported
    # as they were read.
    terminal = {_store(operation, False), _quiescent(operation)}
    assert report.finished_saving == {operation}
    assert terminal <= report.connector_completions
    assert {c.channel for c in report.connector_completions - terminal} <= {
        DENSE_PAGE_SOURCE_SAFE_CHANNEL
    }
    if save_mode == "serial":  # chunk 0 was never read; pipelined, it was
        assert _safe(operation, 0) in report.connector_completions
    reported = set().union(*(o.connector_completions for o in pusher.sent))
    assert {_safe(operation, i) for i in range(3)} <= reported


def test_save_reports_stay_for_the_poll_when_pushing_is_off(
    cluster, make_worker, monkeypatch
):
    monkeypatch.setenv("ATOM_STORE_PUSH_SAVE_REPORTS", "0")
    worker, _ = make_worker(save_slots=8)
    worker._terminal_pusher = pusher = _Pusher()
    request = _save_req(89, 16)
    worker._do_save_req(request)
    assert pusher.sent == []
    assert worker.get_finished().finished_saving == {request.save_operation}
    # Load terminals are pushed all the same.
    load = _load_req(89, hbm=16, lmc=16, block_ids=[0, 1, 2, 3])
    worker._do_load_req(load)
    assert [o.finished_loading for o in pusher.sent] == [{load.load_operation}]


class _RaisingPusher(_Pusher):
    def try_send(self, output):
        raise zmq.ZMQError(zmq.ENOTSOCK)


def test_a_push_that_raises_leaves_the_report_to_the_poll(cluster, make_worker):
    worker, _ = make_worker(save_slots=8)
    worker._terminal_pusher = _RaisingPusher()
    request = _save_req(90, 16)
    worker._do_save_req(request)
    output = worker.get_finished()
    assert output.finished_saving == {request.save_operation}
    assert _store(request.save_operation) in output.connector_completions


def test_a_worker_without_early_release_reports_no_source_safe_groups(
    cluster, make_worker
):
    worker, _ = make_worker(save_slots=8)
    worker._early_release = False  # as on a layout with a state tier
    request = _save_req(86, 24)
    worker._do_save_req(request)
    output = worker.get_finished()
    assert output.finished_saving == {request.save_operation}
    assert not any(
        c.channel == DENSE_PAGE_SOURCE_SAFE_CHANNEL
        for c in output.connector_completions
    )


def test_pushed_and_polled_save_reports_meet_at_the_head(cluster, make_worker):
    """The head's aggregator takes a stage's pushed report and another's polled
    one for the same save alike: the save is done once every stage reported."""
    head = PPKVAggregator(pp_size=2)
    pushing, _ = make_worker(save_slots=8)
    polling, _ = make_worker(save_slots=8)
    pushing._terminal_pusher = pusher = _Pusher()
    request = _save_req(91, 16)
    operation = request.save_operation
    pushing._do_save_req(copy.deepcopy(request))
    polling._do_save_req(copy.deepcopy(request))
    done = KVConnectorOutput()
    for output in pusher.sent:
        done = head.ingest(1, output)
    assert operation not in done.finished_saving  # stage 0 has not reported
    done = head.ingest(0, polling.get_finished())
    assert operation in done.finished_saving
    assert _store(operation) in done.connector_completions
    assert not head.has_pending()


@pytest.mark.parametrize("ok", [True, False])
def test_a_terminal_the_head_pipe_refuses_goes_to_the_poll(cluster, make_worker, ok):
    worker, _ = make_worker()
    worker._terminal_pusher = pusher = _Pusher(takes=False)
    # Nothing to load, or an HBM prefix not on a chunk: refused before any get.
    request = _load_req(39, hbm=16 if ok else 4, lmc=16 if ok else 24, block_ids=[0])
    worker._do_load_req(request)
    assert pusher.sent == []
    output = worker.get_finished()
    assert output.finished_loading == ({request.load_operation} if ok else set())
    assert output.failed_loading == (set() if ok else {request.load_operation})


def test_registration_opens_the_pusher_and_close_closes_it(cluster, one_rank, tmp_path):
    addr = f"ipc://{tmp_path}/kv"
    ctx = zmq.Context()
    head = PPStageTransport(
        0,
        2,
        [f"ipc://{tmp_path}/meta{i}" for i in range(2)],
        f"ipc://{tmp_path}/tok",
        kv_status_addr=addr,
        ctx=ctx,
    )
    worker = MooncakeStoreOffloadConnector(
        _config(
            pp=2,
            extra=_extra(save_pool_mib=1, load_pool_mib=1),
            parallel_config=SimpleNamespace(
                pp_kv_status_addr=addr, pipeline_parallel_rank=1
            ),
        )
    )
    try:
        worker.register_kv_caches(_kv_caches(), num_blocks=8)
        pusher = worker._terminal_pusher
        request = _load_req(40, hbm=16, lmc=16, block_ids=[0, 1, 2, 3])
        worker._do_load_req(request)
        got = []
        for _ in range(50):
            got += head.recv_kv_status(timeout_ms=100)
            if got:
                break
        assert [(r, o.finished_loading) for r, o in got] == [
            (1, {request.load_operation})
        ]
        # A save's report takes the same socket, past the stage's poll.
        save = _save_req(40, 16, skip=16)  # nothing left to save: one terminal
        worker._do_save_req(save)
        got = []
        for _ in range(50):
            got += head.recv_kv_status(timeout_ms=100)
            if got:
                break
        assert [(r, o.finished_saving) for r, o in got] == [(1, {save.save_operation})]
        assert worker.get_finished().finished_saving == set()
    finally:
        worker.close()
        head.close()
        ctx.term()
    assert worker._terminal_pusher is None and pusher._sock.closed


@pytest.mark.parametrize(
    ("pp", "tp", "pcp", "opens"),
    [
        (2, 1, 1, True),
        (1, 1, 1, False),  # no PP: there is no head
        (2, 2, 1, False),  # one rank cannot stand for its stage's other ranks
        (2, 1, 2, False),
    ],
)
def test_the_terminal_pusher_opens_only_for_one_rank_a_stage(
    monkeypatch, pp, tp, pcp, opens
):
    opened = []
    monkeypatch.setattr(
        store_worker_mod,
        "PPKVStatusPusher",
        lambda rank, address: opened.append((rank, address)) or _Pusher(),
    )
    worker = worker_mod.MooncakeStoreOffloadConnector(
        _config(
            pp=pp,
            tp=tp,
            prefill_context_parallel_size=pcp,
            parallel_config=SimpleNamespace(
                pp_kv_status_addr="ipc:///dev/null/kv", pipeline_parallel_rank=1
            ),
        )
    )
    try:
        pusher = worker._open_terminal_pusher()
        assert (pusher is not None) is opens
        assert opened == ([(1, "ipc:///dev/null/kv")] if opens else [])
    finally:
        worker.close()


def test_an_early_load_transfer_failure_quarantines_its_slot(cluster, make_worker):
    worker, _ = make_worker()
    worker._do_save_req(_save_req(36, 16))
    request = _load_req(36, hbm=0, lmc=16, block_ids=list(range(4)))
    worker._client._store.get_codes[_key(request.chunk_hashes, 0)] = (
        store_client.TRANSFER_FAIL
    )
    worker._do_load_req(request)
    assert worker._pool.quarantined("load") == 1
    assert worker._store_distrusted is None
    assert worker.get_finished().failed_loading == {request.load_operation}
    # The next load uses the remaining slots.
    del worker._client._store.get_codes[_key(request.chunk_hashes, 0)]
    again = _load_req(36, hbm=0, lmc=16, block_ids=list(range(4)), generation=1)
    worker._do_load_req(again)
    assert worker.get_finished().finished_loading == {again.load_operation}


@pytest.mark.parametrize("failure", ["status_query", "partial_submit"])
@pytest.mark.parametrize("operation", ["get", "put"])
def test_early_unknown_completion_keeps_late_payload_out_of_reused_slots(
    cluster, make_worker, monkeypatch, failure, operation
):
    """Inject native-boundary failures with payload still pending on return.

    A status-query error loses completion information after all submissions.
    A partial-submit error leaves the first payload pending. Both return
    TRANSFER_FAIL for the affected group while its buffer lifetime is unknown.
    This CPU fixture checks ATOM ownership using delayed reads and writes.
    """
    worker, gpu = make_worker(save_slots=8, load_slots=8)
    store, pool = worker._client._store, worker._pool
    if operation == "get":
        worker._do_save_req(_save_req(36, 16))
        worker.get_finished()
    gpu.calls.clear()
    pending = []
    submitted = []
    monkeypatch.setattr(store_client.CallClock, "seconds", lambda _self: 0.01)

    def fail_with_pending_payload(keys, ptrs, sizes, *args):
        assert len(keys) == 2
        submitted.extend(ptrs)
        payloads = list(zip(keys, ptrs, sizes, strict=True))
        if failure == "partial_submit":
            payloads = payloads[:1]
        for key, ptr, size in payloads:
            data = (
                store.objects[key]
                if operation == "get"
                else ctypes.string_at(ptr, size)
            )
            pending.append((ptr, size, data))
        return [store_client.TRANSFER_FAIL] * len(keys)

    if operation == "get":
        monkeypatch.setattr(store, "batch_get_into", fail_with_pending_payload)
        request = _load_req(36, hbm=0, lmc=16, block_ids=list(range(4)))
        worker._do_load_req(request)
        assert worker.get_finished().failed_loading == {request.load_operation}
        assert gpu.calls == []
        assert worker._store_distrusted is None
        assert keys.STORE_TAINT_KEY not in store.objects
        region = "load"
    else:
        monkeypatch.setattr(store, "batch_put_from", fail_with_pending_payload)
        request = _save_req(36, 16)
        worker._do_save_req(request)
        assert _store(request.save_operation, False) in (
            worker.get_finished().connector_completions
        )
        assert worker._store_distrusted is not None
        assert keys.STORE_TAINT_KEY in store.objects
        region = "save"

    assert len(submitted) == 2
    assert len(pending) == (1 if failure == "partial_submit" else 2)
    assert (pool.quarantined(region), pool.usable(region)) == (2, 6)
    reused = pool.acquire(region, pool.usable(region))
    try:
        assert set(submitted).isdisjoint(slot.ptr for slot in reused)
        for slot in reused:
            slot.tensor.fill_(90)
        for ptr, size, data in pending:
            assert store._is_registered(ptr, size)
            if operation == "get":
                ctypes.memmove(ptr, data, size)
            else:
                assert ctypes.string_at(ptr, size) == data
        assert all(torch.all(slot.tensor == 90) for slot in reused)
    finally:
        pool.release(reused)


@pytest.mark.parametrize("seconds", [0.01, store_client.BATCH_WAIT_S])
def test_lease_expired_after_completed_read_releases_every_slot(
    cluster, make_worker, monkeypatch, seconds
):
    worker, gpu = make_worker(load_slots=8)
    worker._do_save_req(_save_req(36, 16))
    worker.get_finished()
    gpu.calls.clear()
    store, pool = worker._client._store, worker._pool
    original_get = store.batch_get_into

    def expire_completed_read(keys, ptrs, sizes):
        codes = original_get(keys, ptrs, sizes)
        assert codes == [CHUNK_BYTES] * len(keys)
        codes[0] = store_client.LEASE_EXPIRED
        return codes

    monkeypatch.setattr(store, "batch_get_into", expire_completed_read)
    monkeypatch.setattr(store_client.CallClock, "seconds", lambda _self: seconds)
    request = _load_req(36, hbm=0, lmc=16, block_ids=list(range(4)))
    worker._do_load_req(request)
    assert worker.get_finished().failed_loading == {request.load_operation}
    assert gpu.calls == []
    assert pool.quarantined("load") == 0
    assert worker._store_distrusted is None
    available = pool.acquire("load", 8)
    pool.release(available)


def test_a_load_the_batch_wait_gave_up_on_quarantines_only_its_slot(
    cluster, make_worker, slow_calls
):
    worker, _ = make_worker(load_slots=8)
    worker._do_save_req(_save_req(36, 16))
    request = _load_req(36, hbm=0, lmc=16, block_ids=list(range(4)))
    worker._client._store.get_codes[_key(request.chunk_hashes, 0)] = (
        store_client.TRANSFER_FAIL
    )
    worker._do_load_req(request)
    pool = worker._pool
    # The chunk that arrived settled; the one whose RDMA write may still land
    # is out of use for good.
    assert (pool.quarantined("load"), pool.usable("load")) == (1, 7)
    assert worker.get_finished().failed_loading == {request.load_operation}


def test_a_get_that_raises_quarantines_its_window(cluster, make_worker):
    worker, _ = make_worker(load_slots=8)
    worker._do_save_req(_save_req(38, 16))
    worker._client._store.raise_on = "get"
    request = _load_req(38, hbm=0, lmc=16, block_ids=list(range(4)))
    worker._do_load_req(request)
    assert (worker._pool.quarantined("load"), worker._pool.usable("load")) == (2, 6)
    assert worker.get_finished().failed_loading == {request.load_operation}


def test_load_gpu_failure_reports_one_failure(cluster, make_worker):
    worker, gpu = make_worker()
    worker._do_save_req(_save_req(37, 16))
    worker.get_finished()
    gpu.fail_to = True
    request = _load_req(37, hbm=0, lmc=16, block_ids=list(range(4)))
    worker._guard("load", worker._do_load_req, request)
    output = worker.get_finished()
    assert output.failed_loading == {request.load_operation}
    assert output.finished_loading == set()
    assert worker._pool.quarantined("load") == 0


def test_worker_close_releases_everything_once(cluster, make_worker):
    worker, gpu = make_worker()
    store = worker._client._store
    worker.close()
    worker.close()
    assert gpu.closed and store.closed and store.registered == {}
    assert worker._pool is None and worker._client is None


def test_worker_close_keeps_a_pool_a_transfer_may_still_reach(
    cluster, make_worker, slow_calls
):
    worker, _ = make_worker(save_slots=8)
    request = _save_req(39, 16)
    worker._client._store.put_codes[_key(request.chunk_hashes, 1)] = (
        store_client.TRANSFER_FAIL
    )
    worker._do_save_req(request)
    store, pool = worker._client._store, worker._pool
    worker.close()
    # The executors are joined, but the abandoned put's RDMA read may still be
    # posted: the client's teardown ends it, and the memory is never handed out.
    assert store.closed and store.registered == {pool.base_ptr: pool.nbytes}
    assert len(pool_mod._UNSETTLED_ALLOCATIONS) == 1


# --- end to end on CPU: scheduler, worker, aggregation ----------------------


def test_the_scheduler_finds_what_the_worker_stored(cluster, make_worker):
    config = _config()
    scheduler = MooncakeStoreOffloadScheduler(config)
    scheduler._min_load_tokens = 0
    worker, _ = make_worker(
        config=config, namespace=keys.store_namespace(config, CHUNK)
    )
    seq = _seq(40, 44)
    scheduler.update_state_after_alloc(seq)
    seq.num_cached_tokens = 44
    [request] = scheduler.build_connector_meta().requests
    worker._do_save_req(request)
    scheduler.process_completions(worker.get_finished())
    assert scheduler._save_inflight == {}

    # A later turn of the same conversation finds every stored chunk.
    turn = _seq(41, 60)
    assert _completed_match(scheduler, turn) == (40, True)


def test_under_pp_each_stage_fences_a_save_after_the_forwards_it_reads(
    cluster, request
):
    """The PP save frontier runs ahead of the forwards; the fence still covers it.

    Under PP `schedule()` advances `num_cached_tokens` as it dispatches a
    chunk, before any stage has run it, and the save frontier reads that field.
    A stage records a save's producer fence when it takes the save's metadata.
    Every save must cover only chunks whose forward that stage enqueued before.
    """
    from aiter_stub import stubbed_aiter

    with stubbed_aiter():
        from atom.model_engine.engine_core import EngineCore
        from atom.model_engine.pp_engine_core import PPEngineCoreProc

    engine = Scheduler(
        MockConfig(
            pipeline_parallel_size=4,
            kv_cache_block_size=BLOCK,
            num_kvcache_blocks=64,
            max_model_len=128,
            max_num_batched_tokens=16,
        )
    )
    offload = MooncakeStoreOffloadScheduler(_config("offload", pp=4, layers=8))
    request.addfinalizer(offload.close)
    offload._min_load_tokens = 0
    offload.bind_block_manager(engine.block_manager)
    engine.kv_connector = offload
    seq = Sequence(list(range(64)), BLOCK, sampling_params=SamplingParams())
    engine.add(seq)

    def runner(rpcs, *, store_saves=False, acks=None):
        """A stage's workers: they run each call in order, on one stream."""

        def call_func(name, *args, **_kwargs):
            if name == "forward":
                rpcs.append(("forward", args[0]))
                if acks is not None and args[0].pp_completion_ack:
                    acks.append((args[0].req_ids, None))
            elif name == "process_kvconnector_output":
                rpcs.append(("fence", args[0]))  # `start_load_kv` records it
                # Store each save at once, so that every step emits the next.
                for pending_save in args[0].requests if store_saves else []:
                    assert pending_save.save_spec is not None  # nothing to load
                    offload.connector_completion(
                        ConnectorCompletion(
                            DENSE_PAGE_STORE_CHANNEL, pending_save.save_operation, True
                        )
                    )

        return SimpleNamespace(call_func=call_func)

    head_rpcs, sent, acks = [], [], deque()
    head = SimpleNamespace(
        pp_size=4,
        pp_max_inflight=4,
        _stages_push_load_terminals=False,
        scheduler=engine,
        kv_transfer_enabled=True,
        _in_flight=deque(),
        _defer_prefix_hash=False,
        _next_idle_kv_drain=0.0,
        runner_mgr=runner(head_rpcs, store_saves=True, acks=acks),
        # The socket to the downstream stages. Each middle chunk is acked as
        # soon as the head has run it, as if the later stages took no time;
        # no stage ever returns a token.
        pp_transport=SimpleNamespace(
            send_metadata=sent.append,
            recv_completion=lambda **_: acks.popleft() if acks else None,
        ),
        _poll_kv_transfer_progress=lambda: None,
        _poll_dynamic_chunking_calibration=lambda: None,
    )
    for name, owner in (
        ("_dispatch_connector_only_batch", PPEngineCoreProc),
        ("_collect_pp_completions", PPEngineCoreProc),
        ("_dispatch_idle_offload_work", PPEngineCoreProc),
        ("_queue_or_flush_prefill_hashes", PPEngineCoreProc),
        ("_advance_idle_kv_transfer", EngineCore),
    ):
        setattr(head, name, getattr(owner, name).__get__(head))
    # The Store lookup is asynchronous. Establish the answered cold-miss
    # precondition so these steps exercise forward/save fencing rather than
    # depending on whether the lookup thread happened to run between ticks.
    _await_store_lookup(offload, seq)
    # The prompt's four chunks go out back to back. The next step has only
    # the last chunk's save to dispatch, while that chunk still runs.
    PPEngineCoreProc._pp_head_step(head)
    PPEngineCoreProc._pp_head_step(head)
    assert [batch.req_ids for batch, *_ in head._in_flight] == [[seq.id]]

    stage_rpcs = []
    queued = deque(sent)
    stage = SimpleNamespace(
        is_last=False,
        kv_transfer_enabled=True,
        utility_queue=None,
        utility_handler=SimpleNamespace(
            process_queue=lambda *_: None, push_metrics=lambda **_: None
        ),
        scheduler=SimpleNamespace(
            publish_kv_events=lambda: None,
            shutdown_kv_events=lambda: None,
            close_kv_connector=lambda: None,
        ),
        runner_mgr=runner(stage_rpcs),
        pp_transport=SimpleNamespace(
            recv_metadata=lambda **_: queued.popleft() if queued else None
        ),
        pull_and_process_input_queue=lambda: not queued,  # stop once drained
        _is_engine_held=lambda: False,
        _poll_and_send_kv_status=lambda: None,
        pp_loop_metrics=PPLoopMetrics(1),
    )
    PPEngineCoreProc._downstream_busy_loop(stage)

    for rpcs in (head_rpcs, stage_rpcs):
        assert sum(kind == "forward" for kind, _ in rpcs) == 4
        enqueued, saves = 0, []
        for kind, item in rpcs:
            if kind == "forward":
                [start] = item.num_cached_tokens
                [tokens] = item.num_scheduled_tokens
                enqueued = start + int(tokens)
                continue
            for saved_request in item.requests:
                end = len(saved_request.chunk_hashes) // keys.DIGEST_BYTES * CHUNK
                # The fence recorded here orders the save after these only.
                assert end <= enqueued
                saves.append((saved_request.save_spec.skip_leading_tokens, end))
        # Each chunk is saved by the step after its own, before any stage
        # returned it, and the head and the stage see the same saves.
        assert saves == [(0, 16), (16, 32), (32, 48), (48, 64)]


def test_a_failing_save_is_retried_after_a_pause_that_grows(
    cluster, make_worker, scheduler_clock
):
    config = _config()
    scheduler = MooncakeStoreOffloadScheduler(config)
    worker, _ = make_worker(
        config=config, namespace=keys.store_namespace(config, CHUNK)
    )
    seq = _seq(43, 44)
    scheduler.update_state_after_alloc(seq)
    seq.num_cached_tokens = 44

    def step():
        requests = scheduler.build_connector_meta().requests
        for request in requests:
            worker._do_save_req(request)
        scheduler.process_completions(worker.get_finished())
        return len(requests)

    # A full Store fails every put at once, and the base retries a failed
    # save on the next step: without a pause every PP stage would re-pack it
    # every step.
    cluster.put_code = store_client.NO_AVAILABLE_HANDLE
    assert step() == 1
    assert step() == 0
    scheduler_clock.now += 1.0
    assert step() == 1  # failed again: the next pause is 2 s
    scheduler_clock.now += 1.0
    assert step() == 0
    scheduler_clock.now += 1.0
    cluster.put_code = None
    assert step() == 1
    assert scheduler._save_inflight == {}
    # Stored: the next save goes out at once.
    assert scheduler._failed_saves_in_a_row == 0
    later = _seq(44, 20)
    scheduler.update_state_after_alloc(later)
    later.num_cached_tokens = 20
    assert step() == 1


def test_a_failed_save_the_base_retires_pauses_no_other_save(
    cluster, make_worker, scheduler_clock
):
    config = _config()
    scheduler = MooncakeStoreOffloadScheduler(config)
    worker, _ = make_worker(
        config=config, namespace=keys.store_namespace(config, CHUNK)
    )
    finished = _seq(47, 16)
    scheduler.update_state_after_alloc(finished)
    finished.num_cached_tokens = 16
    [request] = scheduler.build_connector_meta().requests
    # Its request finishes while the save runs (teardown marks it so), and
    # the Store refuses the save: the base retires it rather than retry it.
    finished._offload_finished = True
    cluster.put_code = store_client.NO_AVAILABLE_HANDLE
    worker._do_save_req(request)
    scheduler.process_completions(worker.get_finished())
    assert "47" not in scheduler._save_tracker
    # Nothing is retried, so nothing is paced: no pause, no streak.
    assert scheduler._failed_saves_in_a_row == 0
    assert scheduler._saves_paused_until == 0.0
    cluster.put_code = None
    live = _seq(48, 16, offset=100)
    scheduler.update_state_after_alloc(live)
    live.num_cached_tokens = 16
    assert [r.req_id for r in scheduler.build_connector_meta().requests] == [48]


class _ClockedTime:
    """The ``time`` module with ``monotonic`` read from ``now``."""

    def __init__(self, now):
        self.monotonic = now

    def __getattr__(self, name):
        return getattr(time, name)


def _failing_save_step(scheduler, worker, clock, *, advance=60.0):
    """Dispatch what the scheduler emits, store it, report it, move the clock.

    The clock moves past the longest retry pause (`_SAVE_RETRY_MAX_S`), so a
    retry the base sets up goes out on the next step.
    """
    requests = scheduler.build_connector_meta().requests
    for request in requests:
        worker._do_save_req(request)
    scheduler.process_completions(worker.get_finished())
    clock.now += advance
    return len(requests)


def test_a_save_the_store_keeps_failing_is_dropped_after_its_retries(
    cluster, make_worker, scheduler_clock, monkeypatch
):
    # A client whose every put fails used to retry its saves forever: the
    # request kept its blocks (and its state slot) for good.
    monkeypatch.setenv("OFFLOAD_MAX_FAILED_SAVE_RETRIES", "3")
    config = _config()
    scheduler = MooncakeStoreOffloadScheduler(config)
    worker, _ = make_worker(
        config=config, namespace=keys.store_namespace(config, CHUNK)
    )
    seq = _seq(43, 44)
    scheduler.update_state_after_alloc(seq)
    seq.num_cached_tokens = 44
    cluster.put_code = store_client.NO_AVAILABLE_HANDLE

    sent = [_failing_save_step(scheduler, worker, scheduler_clock) for _ in range(8)]

    # The first attempt and three retries, then nothing more.
    assert sent == [1, 1, 1, 1, 0, 0, 0, 0]
    assert "43" not in scheduler._save_tracker
    assert not scheduler.should_defer_free(seq)
    assert not scheduler.has_pending_work()
    assert scheduler._failed_save_retries == {}
    assert scheduler._save_progress == {}
    # The store recovers: another request's save still goes out.
    cluster.put_code = None
    later = _seq(44, 20, offset=100)
    scheduler.update_state_after_alloc(later)
    later.num_cached_tokens = 20
    assert _failing_save_step(scheduler, worker, scheduler_clock) == 1
    assert scheduler._save_inflight == {}


def test_a_stored_save_gives_the_request_its_retries_back(
    cluster, make_worker, scheduler_clock, monkeypatch
):
    monkeypatch.setenv("OFFLOAD_MAX_FAILED_SAVE_RETRIES", "3")
    config = _config()
    scheduler = MooncakeStoreOffloadScheduler(config)
    worker, _ = make_worker(
        config=config, namespace=keys.store_namespace(config, CHUNK)
    )
    seq = _seq(45, 64)
    scheduler.update_state_after_alloc(seq)
    seq.num_cached_tokens = 32

    # Two failures, then the store takes the save: no drop.
    cluster.put_code = store_client.NO_AVAILABLE_HANDLE
    assert _failing_save_step(scheduler, worker, scheduler_clock) == 1
    assert _failing_save_step(scheduler, worker, scheduler_clock) == 1
    assert scheduler._failed_save_retries["45"][1] == 2
    cluster.put_code = None
    assert _failing_save_step(scheduler, worker, scheduler_clock) == 1
    assert "45" not in scheduler._failed_save_retries
    assert scheduler._save_tracker["45"][1] == 32

    # Three more failures on the next range: within a budget that started
    # over (four retries in all would have dropped it otherwise).
    seq.num_cached_tokens = 64
    cluster.put_code = store_client.NO_AVAILABLE_HANDLE
    for _ in range(3):
        assert _failing_save_step(scheduler, worker, scheduler_clock) == 1
    assert scheduler._save_tracker["45"][0] is seq
    cluster.put_code = None
    assert _failing_save_step(scheduler, worker, scheduler_clock) == 1
    assert scheduler._save_tracker["45"][1] == 64
    assert scheduler._save_inflight == {}
    assert "45" not in scheduler._failed_save_retries


def test_retries_of_one_range_cannot_outlive_the_abandon_timeout(
    cluster, make_worker, scheduler_clock, monkeypatch
):
    # However many retries are allowed, a save that makes no progress -- no
    # new range, nothing stored -- for `save_abandon_timeout_s` is dropped.
    monkeypatch.setenv("OFFLOAD_MAX_FAILED_SAVE_RETRIES", "1000")
    # The base's progress clock and the reclaim clock it restarts read the
    # same hand-advanced clock as the store scheduler's pause.
    for module in (chunked_scheduler_mod, offload_common_mod):
        monkeypatch.setattr(
            module, "time", _ClockedTime(lambda: scheduler_clock.now), raising=True
        )
    config = _config()
    scheduler = MooncakeStoreOffloadScheduler(config)
    assert scheduler.save_abandon_timeout_s() == 300.0
    worker, _ = make_worker(
        config=config, namespace=keys.store_namespace(config, CHUNK)
    )
    seq = _seq(46, 44)
    scheduler.update_state_after_alloc(seq)
    seq.num_cached_tokens = 44
    # Parked as the engine parks a finished request whose save is pending.
    start = scheduler_clock.now
    seq._deferred_save_at = start
    cluster.put_code = store_client.NO_AVAILABLE_HANDLE

    stamps = []
    elapsed = 0.0
    while "46" in scheduler._save_tracker:
        assert elapsed < 3600.0, "the failing save was never given up"
        if _failing_save_step(scheduler, worker, scheduler_clock, advance=30.0):
            stamps.append(seq._deferred_save_at - start)
        elapsed = scheduler_clock.now - start

    # Each retry still restarts the reclaim clock: the workers count its
    # source read deadline from its own dispatch. But the retries stop once
    # the first dispatch is a timeout old.
    assert stamps == pytest.approx([30.0 * i for i in range(11)])
    assert not scheduler.should_defer_free(seq)
    assert scheduler._failed_save_retries == {}


class _CannotNarrow:
    """The store scheduler behind a composite whose other leg cannot narrow
    its protection -- a P/D send in flight, as `MultiConnector` answers then.

    The finished request is deferred whole, its state slot with it, and the
    store never learns it finished (`_offload_finished`), so a failed save is
    retried instead of retired.
    """

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def protected_block_ids(self, seq):
        return None


def test_a_request_whose_save_keeps_failing_gives_back_its_state_slot(
    cluster, make_worker, scheduler_clock, monkeypatch
):
    from atom.model_engine.kv_block import STATE_SLOT_CLASS

    monkeypatch.setenv("OFFLOAD_MAX_FAILED_SAVE_RETRIES", "3")
    engine = Scheduler(
        MockConfig(
            max_num_seqs=2,
            max_model_len=64,
            max_num_batched_tokens=64,
            kv_cache_block_size=BLOCK,
            num_kvcache_blocks=32,
            pool_entries={STATE_SLOT_CLASS: 1},
        )
    )
    seq = Sequence(list(range(1, 17)), BLOCK, has_per_req_cache=True)
    engine.add(seq)
    batch, seqs = engine.schedule()
    no_tokens = ScheduledBatchOutput(
        req_ids=[],
        token_ids=[],
        num_rejected=None,
        num_bonus=None,
        draft_token_ids=None,
        is_deferred_out=True,
    )
    engine.postprocess(list(seqs.values()), no_tokens, batch=batch)
    assert seq.state_slot >= 0 and seq.block_table

    config = _config()
    store = MooncakeStoreOffloadScheduler(config)
    worker, _ = make_worker(
        config=config, namespace=keys.store_namespace(config, CHUNK)
    )
    store.update_state_after_alloc(seq)
    seq.num_cached_tokens = 16
    engine.kv_connector = _CannotNarrow(store)
    cluster.put_code = store_client.NO_AVAILABLE_HANDLE

    # The request finishes with its save still to store: deferred whole.
    seq.status = SequenceStatus.ABORTED
    assert engine.postprocess([], no_tokens) == [seq]
    assert seq.id in engine.deferred_free_blocks
    assert seq.state_slot >= 0

    sent = 0
    for _ in range(8):
        for request in store.build_connector_meta().requests:
            worker._do_save_req(request)
            sent += 1
        engine._update_from_kv_xfer_finished(worker.get_finished())
        scheduler_clock.now += 60.0

    assert sent == 4  # the first attempt and three retries
    assert seq.id not in engine.deferred_free_blocks
    assert seq.state_slot == -1 and not seq.block_table
    assert not store.has_pending_work()


@pytest.mark.parametrize("stored_last", [True, False])
def test_a_save_stored_after_another_failed_ends_the_pause(
    cluster, make_worker, scheduler_clock, stored_last
):
    config = _config()
    scheduler = MooncakeStoreOffloadScheduler(config)
    worker, _ = make_worker(
        config=config, namespace=keys.store_namespace(config, CHUNK)
    )
    for seq in (_seq(45, 16), _seq(46, 16, offset=100)):
        scheduler.update_state_after_alloc(seq)
        seq.num_cached_tokens = 16
    # Both saves are in flight at once, and the Store refuses one of them.
    requests = {r.req_id: r for r in scheduler.build_connector_meta().requests}
    assert sorted(requests) == [45, 46]
    worker._client._store.put_codes[
        _key(requests[45].chunk_hashes, 1, namespace=worker._namespace)
    ] = store_client.NO_AVAILABLE_HANDLE
    for req_id in [45, 46] if stored_last else [46, 45]:
        worker._do_save_req(requests[req_id])
        scheduler.process_completions(worker.get_finished())
    retried = [r.req_id for r in scheduler.build_connector_meta().requests]
    if stored_last:
        # Stored after the failure paused saves: the retry goes out at once.
        assert retried == [45]
    else:
        # The failure reported last, so its pause holds.
        assert retried == []
        scheduler_clock.now += 1.0
        assert [r.req_id for r in scheduler.build_connector_meta().requests] == [45]


def test_a_stage_that_stops_early_still_completes_every_quorum(cluster, make_worker):
    stages = [make_worker(rank=rank, world=2, save_slots=8)[0] for rank in range(2)]
    request = _save_req(42, 40)
    stages[1]._client._store.put_codes[
        _key(request.chunk_hashes, 1, rank=1, world=2)
    ] = store_client.NO_AVAILABLE_HANDLE
    aggregator = PPKVAggregator(pp_size=2)
    merged = []
    for rank, stage in enumerate(stages):
        stage._do_save_req(copy.deepcopy(request))
        merged.append(aggregator.ingest(rank, stage.get_finished()))
    operation = request.save_operation
    assert merged[1].finished_saving == {operation}
    assert merged[1].connector_completions == {
        _store(operation, False),
        _quiescent(operation),
        *(_safe(operation, index) for index in range(5)),
    }
    assert not aggregator.has_pending()


# --- registration and startup ------------------------------------------------


def test_registered_as_an_offload_backend():
    assert KVConnectorFactory.canonical_name("mooncake_store") == "mooncake_store"
    assert KVConnectorFactory.is_offload_backend("mooncake_store")
    assert not KVConnectorFactory.is_offload_backend("mooncake")


def test_factory_builds_both_halves(cluster):
    scheduler = KVConnectorFactory.create_connector(_config(), role="scheduler")
    worker = KVConnectorFactory.create_connector(_config(), role="worker")
    try:
        assert isinstance(scheduler, MooncakeStoreOffloadScheduler)
        assert scheduler.is_offload and not scheduler.is_producer
        assert isinstance(worker, MooncakeStoreOffloadConnector)
        assert worker.chunk_size == CHUNK and worker._early_release
    finally:
        worker.close()


def _kv_caches(num_blocks=8):
    # MLA-like: token-major rows, one plane per layer.
    return {
        f"layer_{i}": KVCacheTensor(
            layer_num=i,
            k_cache=torch.zeros((num_blocks * BLOCK, 1, 8), dtype=torch.uint8),
            index_cache=None,
        )
        for i in range(2)
    }


@pytest.fixture
def one_rank(monkeypatch):
    monkeypatch.setattr(
        store_worker_mod,
        "_tp_group",
        lambda: SimpleNamespace(world_size=1, rank_in_group=0),
    )


def _registering_config():
    return _config(extra=_extra(save_pool_mib=1, load_pool_mib=1))


@pytest.mark.parametrize("replays", [False, None])
def test_v41_registration_requires_explicit_page_replay(cluster, one_rank, replays):
    config = _registering_config()
    config.hf_config.model_type = "deepseek_v41"
    config.enable_encoder_swa_bounded_replay = True
    transfer = SimpleNamespace(
        state_backend=SimpleNamespace(
            state_transfer=lambda: SimpleNamespace(replays=replays, copies=False)
        )
    )
    worker = MooncakeStoreOffloadConnector(config)
    try:
        with pytest.raises(ValueError, match="requires the PAGE replay contract"):
            worker.register_kv_caches(
                _kv_caches(), transfer_tensors=transfer, num_blocks=8
            )
        assert not cluster.stores
    finally:
        worker.close()


def test_v41_registration_uses_pages_without_request_slots(
    cluster, one_rank, monkeypatch
):
    from atom.kv_transfer.offload import page_codec as dsv4_codec

    config = _registering_config()
    config.hf_config.model_type = "deepseek_v41"
    config.enable_encoder_swa_bounded_replay = True
    pages = [object()]
    transfer = SimpleNamespace(
        block_regions=pages,
        paged_state_checkpoint_spec=None,
        execute_paged_state_copies=None,
        slot_regions=[object()],
        num_slots=64,
        block_tensor_views=[SimpleNamespace(device=torch.device("cpu"))],
        num_blocks=8,
        state_backend=SimpleNamespace(
            state_transfer=lambda: SimpleNamespace(replays=True, copies=False)
        ),
    )
    transfer.without_slots = lambda: SimpleNamespace(
        **{**vars(transfer), "slot_regions": [], "num_slots": 0}
    )
    selected = {}

    def page_codec(**kwargs):
        selected.update(kwargs)
        # The fixture's fake transfer engine uses CPU bytes. Keep its normal
        # codec while verifying which PAGE/SLOT contract registration selects.
        codec = DenseKVByteCodec(_kv_caches(), num_blocks=8)
        monkeypatch.setattr(
            type(codec), "has_fused_chunk_major_staging", property(lambda self: True)
        )
        return codec

    monkeypatch.setattr(dsv4_codec, "DSV4PageSlotCodec", page_codec)
    worker = MooncakeStoreOffloadConnector(config)
    original_slots = transfer.slot_regions
    try:
        worker.register_kv_caches({}, transfer_tensors=transfer, num_blocks=8)
        assert selected["page_regions"] is pages
        assert selected["slot_regions"] == ()
        assert selected["num_slots"] == 0
        assert selected["num_blocks"] == 8
        assert transfer.slot_regions is original_slots
        assert len(transfer.slot_regions) == 1
        assert transfer.num_slots == 64
        assert worker._pool is not None
    finally:
        worker.close()


def test_pure_page_codec_still_refuses_live_pd_slot():
    from atom.kv_transfer.offload.page_codec import pure_page_codec

    with pytest.raises(ValueError, match="requires empty SLOT"):
        pure_page_codec(
            SimpleNamespace(block_regions=[object()], slot_regions=[object()]), 8
        )


def test_registration_warms_the_copies_on_its_pool(cluster, one_rank, monkeypatch):
    """Before the first save or load: their first builds and loads would hold
    the GIL on the thread that copies, against the forward thread."""
    warmed = []
    monkeypatch.setattr(
        MooncakeStoreOffloadConnector,
        "_warm_copies",
        lambda self, pool, gpu: warmed.append((pool, gpu)),
    )
    worker = MooncakeStoreOffloadConnector(_registering_config())
    try:
        worker.register_kv_caches(_kv_caches(), num_blocks=8)
        assert warmed == [(worker._pool, worker._gpu_connector)]
    finally:
        worker.close()


@pytest.mark.parametrize("early_release", [True, False])
def test_registration_records_source_safe_events_only_for_early_release(
    cluster, one_rank, monkeypatch, early_release
):
    """Without early block release no scheduler reads per-chunk source-safe
    groups: the staged path then records no event and polls none."""
    built = []
    real = store_worker_mod.BlockGPUConnector

    def capture(*args, **kwargs):
        built.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(store_worker_mod, "BlockGPUConnector", capture)
    worker = MooncakeStoreOffloadConnector(_registering_config())
    worker._early_release = early_release
    try:
        worker.register_kv_caches(_kv_caches(), num_blocks=8)
        [kwargs] = built
        callback = kwargs["source_safe_callback"]
        assert (callback == worker._source_group_safe) is early_release
        assert (callback is None) is not early_release
        assert kwargs["source_safe_batch"] == worker._batched_save_reports
    finally:
        worker.close()


def test_registration_builds_the_pool_and_probes_the_store(cluster, one_rank):
    worker = MooncakeStoreOffloadConnector(_registering_config())
    try:
        worker.register_kv_caches(_kv_caches(), num_blocks=8)
        [store] = cluster.stores
        pool = worker._pool
        # 2 layers x 4 tokens x 8 bytes per block, two blocks per chunk.
        assert worker._chunk_bytes == pool.chunk_bytes == 128
        assert store.registered == {pool.base_ptr: pool.nbytes}
        assert (pool.capacity("save"), pool.capacity("load")) == (256, 256)
        puts = [call for call in store.calls if call[0] == "put"]
        assert len(puts) == 1 and "/probe/w0/" in puts[0][1][0]
        assert store.put_group_ids == [None]  # the probe's key is not grouped
        assert store.objects == {}  # the probe removed its key
        assert ("remove", puts[0][1][0], True) in store.calls
        assert worker._namespace == keys.store_namespace(worker._config, CHUNK)
        assert not worker._in_place  # the fused staging kernel needs a GPU
    finally:
        worker.close()
    assert store.closed and store.registered == {}


def test_the_kv_budget_holds_back_the_transfer_pool_it_allocates(
    cluster, one_rank, monkeypatch
):
    for name in ("OFFLOAD_COPY_WORKERS", "OFFLOAD_LOAD_WORKERS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("OFFLOAD_GPU_STAGING_MAX_BYTES", raising=False)
    config = _config(extra=_extra(save_pool_mib=3, load_pool_mib=5))
    # Asked through the factory, before any connector exists, as the model
    # runner sizes the KV cache: both regions and the base's alignment, and a
    # staging buffer for each of the one save and one load thread.
    reserve = KVConnectorFactory.kv_budget_reserve_bytes(config)
    pool_bytes = (3 + 5) * (1 << 20) + (2 << 20)
    assert reserve == pool_bytes + 2 * (48 << 20)
    # Beside a P/D connector that reserves nothing, under `multi`, as
    # ATOM_KV_OFFLOAD composes it.
    multi = copy.copy(config)
    multi.kv_transfer_config = {
        "kv_connector": "multi",
        "connectors": [{"kv_connector": "pool_free"}, config.kv_transfer_config],
    }
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(
            KVConnectorFactory._registry,
            "pool_free",
            {
                "worker_module": "atom.kv_transfer.disaggregation.base",
                "worker_class": "KVConnectorBase",
                "scheduler_module": "atom.kv_transfer.disaggregation.base",
                "scheduler_class": "KVConnectorSchedulerBase",
            },
        )
        patch.setitem(KVConnectorFactory._aliases, "pool_free", "pool_free")
        assert KVConnectorFactory.kv_budget_reserve_bytes(multi) == reserve
    worker = MooncakeStoreOffloadConnector(config)
    try:
        worker.register_kv_caches(_kv_caches(), num_blocks=8)
        # What registration allocates is what was held back for the pool.
        assert worker._pool._backing.numel() == pool_bytes
    finally:
        worker.close()


def test_the_kv_budget_holds_back_a_staging_buffer_per_copy_thread(
    cluster, one_rank, monkeypatch
):
    # A window whose slots are scattered stages through the block GPU
    # connector, which keeps a buffer per save and load thread, allocated
    # after the KV cache is sized. However many chunks a buffer is asked for,
    # it stops at a bound the KV budget held back for every thread.
    monkeypatch.setenv("OFFLOAD_COPY_WORKERS", "2")
    monkeypatch.setenv("OFFLOAD_LOAD_WORKERS", "3")
    monkeypatch.setenv("OFFLOAD_GPU_STAGING_CHUNKS", "1000000")
    monkeypatch.delenv("OFFLOAD_GPU_STAGING_MAX_BYTES", raising=False)
    config = _registering_config()
    pool_bytes = 2 * (1 << 20) + (2 << 20)

    def registered_buffer_bytes() -> int:
        worker = MooncakeStoreOffloadConnector(config)
        try:
            worker.register_kv_caches(_kv_caches(), num_blocks=8)
            assert worker.save_workers + worker.load_workers == 5
            return worker._gpu_connector.gpu_staging_buffer_bytes
        finally:
            worker.close()

    reserve = KVConnectorFactory.kv_budget_reserve_bytes(config)
    assert reserve == pool_bytes + 5 * (48 << 20)
    assert registered_buffer_bytes() == 48 << 20
    # A bound set in the environment is the one held back. 128-byte chunks.
    monkeypatch.setenv("OFFLOAD_GPU_STAGING_MAX_BYTES", "1000")
    reserve = KVConnectorFactory.kv_budget_reserve_bytes(config)
    assert reserve == pool_bytes + 5 * 1000
    assert registered_buffer_bytes() == 7 * 128
    # One that cannot hold a chunk refuses to start.
    monkeypatch.setenv("OFFLOAD_GPU_STAGING_MAX_BYTES", "100")
    worker = MooncakeStoreOffloadConnector(config)
    try:
        with pytest.raises(ValueError, match="at least one LMCache chunk"):
            worker.register_kv_caches(_kv_caches(), num_blocks=8)
    finally:
        worker.close()


def test_a_failed_probe_stops_startup_and_releases_the_pool(cluster, one_rank):
    cluster.silent_gets = True
    worker = MooncakeStoreOffloadConnector(_registering_config())
    try:
        with pytest.raises(RuntimeError, match="differs from the one written"):
            worker.register_kv_caches(_kv_caches(), num_blocks=8)
        [store] = cluster.stores
        assert store.closed and store.registered == {}
        assert worker._pool is None
        assert pool_mod._UNSETTLED_ALLOCATIONS == []
    finally:
        worker.close()


def test_a_probe_put_refused_placement_releases_the_pool(cluster, one_rank):
    cluster.put_code = store_client.NO_AVAILABLE_HANDLE
    worker = MooncakeStoreOffloadConnector(_registering_config())
    try:
        with pytest.raises(
            RuntimeError, match=r"put of 128 bytes .*NO_AVAILABLE_HANDLE"
        ):
            worker.register_kv_caches(_kv_caches(), num_blocks=8)
        [store] = cluster.stores
        assert store.closed and store.registered == {}
        assert pool_mod._UNSETTLED_ALLOCATIONS == []
    finally:
        worker.close()


@pytest.mark.parametrize("failure", ["batch_wait", "early_transfer_failure", "raise"])
def test_a_probe_transfer_left_unsettled_keeps_the_pool(
    cluster, one_rank, monkeypatch, failure
):
    if failure in {"batch_wait", "early_transfer_failure"}:
        cluster.put_code = store_client.TRANSFER_FAIL
    if failure == "batch_wait":
        monkeypatch.setattr(
            store_client.CallClock, "seconds", lambda _self: store_client.BATCH_WAIT_S
        )
    elif failure == "raise":
        cluster.raise_on = "put"
    worker = MooncakeStoreOffloadConnector(_registering_config())
    try:
        with pytest.raises(RuntimeError, match="TRANSFER_FAIL|put blew up"):
            worker.register_kv_caches(_kv_caches(), num_blocks=8)
        [store] = cluster.stores
        # Startup gives up, but the probe's put may still read its slot: the
        # pool stays registered and allocated while the client tears down.
        assert store.closed and len(store.registered) == 1
        assert len(pool_mod._UNSETTLED_ALLOCATIONS) == 1
        assert worker._pool is None
        # The put may still write: the Store is marked before startup gives up.
        assert keys.STORE_TAINT_KEY in cluster.objects[MASTER]
    finally:
        worker.close()


def test_a_worker_started_on_a_marked_store_loads_nothing(cluster, one_rank, caplog):
    cluster.objects[MASTER] = {keys.STORE_TAINT_KEY: b""}
    worker = MooncakeStoreOffloadConnector(_registering_config())
    try:
        with caplog.at_level(logging.ERROR, logger="atom"):
            worker.register_kv_caches(_kv_caches(), num_blocks=8)
        assert f"carries the taint marker {keys.STORE_TAINT_KEY}" in caplog.text
        [store] = cluster.stores
        gets = [call for call in store.calls if call[0] == "get"]  # the probe's
        request = _load_req(70, hbm=0, lmc=16, block_ids=list(range(4)))
        worker._do_load_req(request)
        assert worker.get_finished().failed_loading == {request.load_operation}
        assert [call for call in store.calls if call[0] == "get"] == gets
    finally:
        worker.close()


def test_startup_stops_where_the_store_cannot_say_whether_it_is_marked(
    cluster, one_rank
):
    cluster.exist_codes[keys.STORE_TAINT_KEY] = store_client.RPC_FAIL
    worker = MooncakeStoreOffloadConnector(_registering_config())
    try:
        with pytest.raises(RuntimeError, match="carries the taint marker"):
            worker.register_kv_caches(_kv_caches(), num_blocks=8)
        [store] = cluster.stores
        assert store.closed and store.registered == {}
        assert worker._pool is None and worker._taint_marker is None
    finally:
        worker.close()


def test_rdma_workers_need_one_qp_and_use_their_pool(cluster, one_rank, monkeypatch):
    config = _config(
        extra=_extra(
            master=None,
            metadata=None,
            pools=POOLS,
            protocol="rdma",
            save_pool_mib=1,
            load_pool_mib=1,
        )
    )
    monkeypatch.setattr(worker_mod, "_device_index", lambda device: 0)
    monkeypatch.setattr(worker_mod, "requester_rdma_device", lambda index, cfg: "rdma3")
    monkeypatch.delenv("MC_NUM_QP_PER_EP", raising=False)
    worker = MooncakeStoreOffloadConnector(config)
    try:
        with pytest.raises(ValueError, match="MC_NUM_QP_PER_EP=1"):
            worker.register_kv_caches(_kv_caches(), num_blocks=8)
        monkeypatch.setenv("MC_NUM_QP_PER_EP", "1")
        monkeypatch.setenv("MC_MS_AUTO_DISC", "1")
        with pytest.raises(ValueError, match="MC_MS_AUTO_DISC"):
            worker.register_kv_caches(_kv_caches(), num_blocks=8)
        monkeypatch.delenv("MC_MS_AUTO_DISC")
        worker.register_kv_caches(_kv_caches(), num_blocks=8)
        [store] = cluster.stores
        assert store.setup_args[4:] == ("rdma", "rdma3", "10.0.0.1:26351")
        assert store.setup_args[1] == "http://10.0.0.1:26380/metadata"
    finally:
        worker.close()


# --- ATOM_KV_OFFLOAD -----------------------------------------------------------


def test_kv_offload_mode_selects_the_store_connector():
    extra = {"mooncake_store.master": MASTER, "mooncake_store.metadata": METADATA}
    offload = kv_offload_connector_config("mooncake_store", json.dumps(extra))
    assert offload == {
        "kv_connector": "mooncake_store",
        "kv_role": "offload",
        "kv_connector_extra_config": extra,
    }
    producer = {"kv_connector": "mooncake", "kv_role": "kv_producer"}
    assert json.loads(compose_kv_offload_config(json.dumps(producer), offload)) == {
        "kv_connector": "multi",
        "connectors": [producer, offload],
    }
    existing = {"kv_connector": "multi", "connectors": [offload]}
    with pytest.raises(ValueError, match="conflicts with an offload connector"):
        compose_kv_offload_config(
            json.dumps(existing), kv_offload_connector_config("lmcache", "")
        )


@pytest.mark.parametrize(
    ("transfer", "offload_already"),
    [
        # Any name or alias the factory registered as an offload tier, as it
        # resolves them: any case, outer whitespace ignored.
        ({"kv_connector": " LMCacheMPConnector "}, True),
        ({"kv_connector": "LMCACHECONNECTORV1"}, True),
        ({"kv_connector": "Mooncake_Store"}, True),
        # A P/D transport, or a name the factory does not know, is not one.
        ({"kv_connector": "mooncake", "kv_role": "kv_producer"}, False),
        ({"kv_connector": "not_registered"}, False),
    ],
)
def test_kv_offload_refuses_a_second_offload_tier_the_factory_names(
    transfer, offload_already
):
    offload = kv_offload_connector_config("mooncake_store", "")
    if offload_already:
        with pytest.raises(ValueError, match="conflicts with an offload connector"):
            compose_kv_offload_config(json.dumps(transfer), offload)
    else:
        assert json.loads(compose_kv_offload_config(json.dumps(transfer), offload))[
            "connectors"
        ] == [transfer, offload]


def test_kv_offload_knows_every_offload_tier_the_factory_registers(monkeypatch):
    # One registered later is an offload tier as soon as the factory says so.
    entry = dict(KVConnectorFactory._registry["mooncake_store"])
    monkeypatch.setitem(KVConnectorFactory._registry, "new_tier", entry)
    monkeypatch.setitem(KVConnectorFactory._aliases, "new_tier", "new_tier")
    monkeypatch.setitem(KVConnectorFactory._offload, "new_tier", True)
    with pytest.raises(ValueError, match="conflicts with an offload connector"):
        compose_kv_offload_config(
            json.dumps({"kv_connector": "New_Tier"}),
            kv_offload_connector_config("mooncake_store", ""),
        )


def test_the_launcher_names_the_offload_tiers_the_factory_registers():
    # The launcher refuses an offload connector in its P/D config before
    # anything starts, without ATOM; its list is the factory's.
    script = (
        Path(__file__).resolve().parents[1]
        / ".github/scripts/atomesh/pd_server_atom.sh"
    ).read_text()
    body = script[script.index("kv_transfer_offload_connector() {") :]
    listed = body[body.index("for name in") + len("for name in") : body.index("; do")]
    names = set(listed.replace("\\\n", " ").split())
    assert names == {
        alias
        for alias, name in KVConnectorFactory._aliases.items()
        if KVConnectorFactory.is_offload_backend(name)
    }


# --- in-place copies -----------------------------------------------------------

# A chunk that fills its slot exactly, so a window of slots is one buffer.
PAGE_BLOCK_BYTES = 2048
PAGE_CHUNK_BYTES = PAGE_BLOCK_BYTES * CHUNK // BLOCK  # 4096: no padding


def _page_pattern(block: int) -> bytes:
    return bytes((block * 11 + i) % 253 for i in range(PAGE_BLOCK_BYTES))


class FakeStream:
    def __init__(self) -> None:
        self.waited: list = []
        self.synchronized = 0

    def wait_event(self, event):
        self.waited.append(event)

    def synchronize(self):
        self.synchronized += 1


class FakeInPlaceCodec:
    """The dense codec's prepared API over host bytes, block by block."""

    has_fused_chunk_major_staging = True
    supports_strided_restore = False

    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.kv: dict[int, bytes] = {}
        self.calls: list[tuple] = []
        self.fail = False

    def prepare_block_id_groups(self, groups, *, device, stream):
        self.calls.append(("prepare", [[list(chunk) for chunk in g] for g in groups]))
        return SimpleNamespace(groups=groups, stream=stream)

    def gpu_to_chunk_major_device_buffer_prepared(self, buf, owner, index, *, stream):
        assert stream is owner.stream
        if self.fail:
            raise RuntimeError("pack failed")
        blocks = [block for chunk in owner.groups[index] for block in chunk]
        data = b"".join(self.kv.get(b, _page_pattern(b)) for b in blocks)
        buf[: len(data)].copy_(torch.frombuffer(bytearray(data), dtype=torch.uint8))
        self.calls.append(("pack", blocks))

    def chunk_major_device_buffer_to_gpu_prepared(self, buf, owner, index, *, stream):
        assert stream is owner.stream
        blocks = [block for chunk in owner.groups[index] for block in chunk]
        data = buf.numpy().tobytes()
        for position, block in enumerate(blocks):
            start = position * PAGE_BLOCK_BYTES
            self.kv[block] = data[start : start + PAGE_BLOCK_BYTES]
        self.calls.append(("unpack", blocks))


@pytest.fixture
def make_in_place_worker(cluster, monkeypatch):
    """A worker whose windows take the in-place path over a host pool."""
    built = []

    def build(*, save_slots=8, load_slots=8, chunk_bytes=PAGE_CHUNK_BYTES, codec=None):
        worker = MooncakeStoreOffloadConnector(_config())
        gpu = FakeGPUConnector(worker._source_group_safe)
        gpu.gpu_staging_chunk_bytes = chunk_bytes
        codec = FakeInPlaceCodec() if codec is None else codec
        stream = FakeStream()
        client = store_client.MooncakeStoreClient(
            local_hostname="10.0.0.2",
            metadata_server=METADATA,
            master_server_addr=MASTER,
            protocol="tcp",
            rdma_devices="",
        )
        pool = TransferSlotPool(
            device="cpu",
            chunk_bytes=chunk_bytes,
            save_bytes=save_slots * -(-chunk_bytes // SLOT) * SLOT,
            load_bytes=load_slots * -(-chunk_bytes // SLOT) * SLOT,
            client=client,
        )
        worker._gpu_connector, worker._client, worker._pool = gpu, client, pool
        worker._codec = codec
        worker._namespace = NAMESPACE
        worker._rank, worker._world = 0, 1
        worker._chunk_bytes = PAGE_CHUNK_BYTES
        worker._in_place = True
        monkeypatch.setattr(worker, "_in_place_stream", lambda: stream)
        built.append(worker)
        return worker, gpu, codec, stream

    yield build
    for worker in built:
        worker.close()


class FakeStridedCodec(FakeInPlaceCodec):
    """Adds the strided restore: Store slots read in place, padding skipped."""

    supports_strided_restore = True
    block_bytes = 1536  # two blocks make a 3072-byte chunk in a 4096-byte slot

    def chunk_major_strided_buffer_to_gpu_prepared(
        self, buf, owner, index, *, stream, items_per_chunk, chunk_stride_bytes
    ):
        assert stream is owner.stream
        data = buf.numpy().tobytes()
        for chunk, blocks in enumerate(owner.groups[index]):
            assert len(blocks) == items_per_chunk
            for item, block in enumerate(blocks):
                start = chunk * chunk_stride_bytes + item * self.block_bytes
                self.kv[block] = data[start : start + self.block_bytes]
        self.calls.append(("strided", items_per_chunk, chunk_stride_bytes))


class FakeStridedPackCodec(FakeStridedCodec):
    """Also packs padded Store slots in place, as the PAGE codec does."""

    supports_strided_pack = True

    def gpu_to_chunk_major_strided_buffer_prepared(
        self, buf, owner, index, *, stream, items_per_chunk, chunk_stride_bytes
    ):
        assert stream is owner.stream
        if self.fail:
            raise RuntimeError("pack failed")
        for chunk, blocks in enumerate(owner.groups[index]):
            assert len(blocks) == items_per_chunk
            data = b"".join(strided_pattern(block) for block in blocks)
            start = chunk * chunk_stride_bytes
            buf[start : start + len(data)].copy_(
                torch.frombuffer(bytearray(data), dtype=torch.uint8)
            )
        self.calls.append(("strided_pack", items_per_chunk, chunk_stride_bytes))


def strided_pattern(block: int) -> bytes:
    return bytes((block * 13 + i) % 241 for i in range(FakeStridedCodec.block_bytes))


def _strided_pack_worker(make_in_place_worker, monkeypatch, *, on=True, **sizes):
    if on:
        monkeypatch.setenv("ATOM_STORE_STRIDED_PACK", "1")
    else:
        monkeypatch.delenv("ATOM_STORE_STRIDED_PACK", raising=False)
    chunk_bytes = 2 * FakeStridedCodec.block_bytes  # 3072 in a 4096-byte slot
    worker, gpu, codec, stream = make_in_place_worker(
        codec=FakeStridedPackCodec(), chunk_bytes=chunk_bytes, **sizes
    )
    worker._chunk_bytes = chunk_bytes
    return worker, gpu, codec, stream


def test_the_save_thread_packs_padded_slots_in_place(
    cluster, make_in_place_worker, monkeypatch
):
    worker, gpu, codec, _stream = _strided_pack_worker(
        make_in_place_worker, monkeypatch, save_slots=16
    )
    request = _save_req(150, 6 * CHUNK)
    worker._do_save_req(request)  # the save thread's path, the pipeline's too

    assert gpu.calls == []  # never through the staging copy
    assert [call for call in codec.calls if call[0] == "strided_pack"] == [
        ("strided_pack", 2, SLOT)
    ] * 2
    objects = cluster.objects[MASTER]
    for index in range(6):
        expected = strided_pattern(2 * index) + strided_pattern(2 * index + 1)
        assert objects[_key(request.chunk_hashes, index)] == expected
    output = worker.get_finished()
    assert output.finished_saving == {request.save_operation}


def test_padded_slots_stage_unless_the_strided_pack_is_asked_for(
    cluster, make_in_place_worker, monkeypatch
):
    worker, gpu, codec, _stream = _strided_pack_worker(
        make_in_place_worker, monkeypatch, on=False, save_slots=16
    )

    def staged(slots, starts, ends, *, block_ids, producer_event=None):
        # The staging copy: each chunk packed, then copied into its slot.
        gpu.calls.append(("from", list(starts)))
        for slot, start, end in zip(slots, starts, ends, strict=True):
            blocks = block_ids[start // BLOCK : end // BLOCK]
            data = b"".join(strided_pattern(block) for block in blocks)
            slot.tensor.copy_(torch.frombuffer(bytearray(data), dtype=torch.uint8))

    monkeypatch.setattr(gpu, "batched_from_gpu", staged)
    request = _save_req(151, 6 * CHUNK)
    worker._do_save_req(request)
    assert not worker._strided_pack()
    assert [call for call in codec.calls if call[0] == "strided_pack"] == []
    assert len(gpu.calls) == 2  # each window through the staging copy
    # The bytes the strided pack stores (above) are the staged path's.
    objects = cluster.objects[MASTER]
    for index in range(6):
        expected = strided_pattern(2 * index) + strided_pattern(2 * index + 1)
        assert objects[_key(request.chunk_hashes, index)] == expected
    assert worker.get_finished().finished_saving == {request.save_operation}


def test_a_strided_pack_reads_back_through_the_strided_restore(
    cluster, make_in_place_worker, monkeypatch
):
    worker, gpu, codec, _stream = _strided_pack_worker(
        make_in_place_worker, monkeypatch, save_slots=16, load_slots=16
    )
    worker._do_save_req(_save_req(152, 6 * CHUNK))
    worker.get_finished()
    destination = list(range(100, 112))
    load = _load_req(152, hbm=0, lmc=6 * CHUNK, block_ids=destination)
    worker._do_load_req(load)
    assert gpu.calls == []
    for source, block in enumerate(destination):
        assert codec.kv[block] == strided_pattern(source)
    assert worker.get_finished().finished_loading == {load.load_operation}


def test_in_place_load_restores_padded_slots_without_staging(
    cluster, make_in_place_worker
):
    chunk_bytes = 2 * FakeStridedCodec.block_bytes
    worker, gpu, codec, _stream = make_in_place_worker(
        load_slots=8, chunk_bytes=chunk_bytes, codec=FakeStridedCodec()
    )
    worker._chunk_bytes = chunk_bytes
    request = _load_req(43, hbm=8, lmc=40, block_ids=list(range(100, 110)))
    pattern = {}
    for index in range(1, 5):
        data = bytes((index * 37 + i) % 251 for i in range(chunk_bytes))
        cluster.objects[MASTER][_key(request.chunk_hashes, index)] = data
        pattern[index] = data
    worker._do_load_req(request)

    # Two chunks per window, two blocks per chunk: the padded run is unpacked
    # where it lies, never through the staging path.
    assert gpu.calls == []
    assert [c for c in codec.calls if c[0] == "strided"] == [("strided", 2, 4096)] * 2
    for index, data in pattern.items():
        for item in range(2):
            block = 100 + 2 * index + item
            width = FakeStridedCodec.block_bytes
            assert codec.kv[block] == data[item * width : (item + 1) * width]
    assert worker.get_finished().finished_loading == {request.load_operation}


def test_pool_hands_out_a_window_as_one_run(cluster):
    client = _client()
    pool = TransferSlotPool(
        device="cpu",
        chunk_bytes=PAGE_CHUNK_BYTES,
        save_bytes=6 * PAGE_CHUNK_BYTES,
        load_bytes=PAGE_CHUNK_BYTES,
        client=client,
    )
    first = pool.acquire("save", 2)
    second = pool.acquire("save", 3)
    assert [slot.index for slot in first] == [0, 1]
    assert [slot.index for slot in second] == [2, 3, 4]
    run = pool.contiguous_view(second)
    assert run.numel() == 3 * PAGE_CHUNK_BYTES
    assert run.data_ptr() == second[0].ptr
    pool.release(first)
    # Free slots 0, 1 and 5: the lowest run of two is 0-1.
    assert [slot.index for slot in pool.acquire("save", 2)] == [0, 1]
    # Only 5 is free now; 2-4 are taken, so no run of two exists yet.
    pool.release(second)
    pool.quarantine([pool.acquire("save", 1)[0]], reason="test")
    scattered = pool.acquire("save", 2)
    assert [slot.index for slot in scattered] == [3, 4]
    assert pool.contiguous_view(scattered) is not None
    pool.close()


def test_the_pool_hands_out_one_run_of_at_most_n_slots(cluster):
    pool = TransferSlotPool(
        device="cpu",
        chunk_bytes=PAGE_CHUNK_BYTES,
        save_bytes=8 * PAGE_CHUNK_BYTES,
        load_bytes=PAGE_CHUNK_BYTES,
        client=_client(),
    )
    slots = pool.acquire("save", 8)
    pool.release([slots[index] for index in (1, 2, 4, 5, 6)])  # runs 1-2, 4-6
    assert [slot.index for slot in pool.acquire_run("save", 2)] == [1, 2]
    # No run of five: the longest one, without waiting.
    assert [slot.index for slot in pool.acquire_run("save", 5)] == [4, 5, 6]
    assert pool.acquire_run("save", 1) is None
    with pytest.raises(ValueError):
        pool.acquire_run("save", 0)
    pool.quarantine([slot for slot in slots if slot.leased], reason="test")
    with pytest.raises(SlotPoolExhausted):
        pool.acquire_run("save", 1)
    pool.close()


def test_pool_contiguous_view_refuses_gaps_and_padding(cluster):
    padded = TransferSlotPool(
        device="cpu",
        chunk_bytes=CHUNK_BYTES,
        save_bytes=4 * SLOT,
        load_bytes=SLOT,
        client=_client(),
    )
    assert padded.contiguous_view(padded.acquire("save", 2)) is None
    padded.close()
    exact = TransferSlotPool(
        device="cpu",
        chunk_bytes=PAGE_CHUNK_BYTES,
        save_bytes=4 * PAGE_CHUNK_BYTES,
        load_bytes=2 * PAGE_CHUNK_BYTES,
        client=_client(),
    )
    slots = exact.acquire("save", 4)
    assert exact.contiguous_view([slots[0], slots[2]]) is None
    load = exact.acquire("load", 1)
    assert exact.contiguous_view([slots[3], load[0]]) is None
    exact.close()


def test_in_place_save_packs_each_window_once(cluster, make_in_place_worker):
    worker, gpu, codec, stream = make_in_place_worker(save_slots=8)
    request = _save_req(41, 40)
    operation = request.save_operation
    worker._do_save_req(request, producer_event="fence")

    # Windows of two chunks (a quarter of 8 slots), highest first, one pack each;
    # the staging path is never used.
    assert gpu.calls == []
    packs = [call[1] for call in codec.calls if call[0] == "pack"]
    assert packs == [[6, 7, 8, 9], [2, 3, 4, 5], [0, 1]]
    # On a stream of its own the pack waits on the producer's fence device-side.
    assert stream.waited == ["fence"] * 3 and stream.synchronized == 3
    objects = cluster.objects[MASTER]
    for index in range(5):
        expected = _page_pattern(2 * index) + _page_pattern(2 * index + 1)
        assert objects[_key(request.chunk_hashes, index)] == expected
    output = worker.get_finished()
    assert output.finished_saving == {operation}
    assert output.connector_completions == {
        _store(operation),
        _quiescent(operation),
        *(_safe(operation, index) for index in range(5)),
    }


def test_in_place_load_unpacks_each_window_once(cluster, make_in_place_worker):
    worker, gpu, codec, stream = make_in_place_worker(save_slots=8, load_slots=8)
    worker._do_save_req(_save_req(42, 40))
    codec.calls.clear()
    destination = list(range(100, 110))
    load = _load_req(42, hbm=8, lmc=40, block_ids=destination)
    synced = stream.synchronized
    worker._do_load_req(load)

    assert gpu.calls == []
    unpacks = [call[1] for call in codec.calls if call[0] == "unpack"]
    assert unpacks == [[102, 103, 104, 105], [106, 107, 108, 109]]
    # Each window's unpack is waited for before its slots return to the pool.
    assert stream.synchronized - synced == 2
    for chunk in range(1, 5):
        for half in range(2):
            source = 2 * chunk + half
            assert codec.kv[destination[source]] == _page_pattern(source)
    output = worker.get_finished()
    assert output.finished_loading == {load.load_operation}
    assert output.failed_loading == set()


class _FakeDone:
    """A CPU stand-in for the event recorded after a queued unpack."""

    def __init__(self, stream, log):
        self.stream, self.done = stream, False
        log.append(self)

    def query(self):
        return self.done

    def synchronize(self):
        self.done = True
        self.stream.synchronize()


def _without_other_load_flags(monkeypatch):
    """The pipeline's tests run without the stack's other Store flags from the
    environment: `ATOM_STORE_DEFER_UNPACK` is refused beside the pipeline, and
    `ATOM_STORE_SIDE_STREAM_COPY` beside its mode 2."""
    monkeypatch.delenv("ATOM_STORE_DEFER_UNPACK", raising=False)
    monkeypatch.delenv("ATOM_STORE_SIDE_STREAM_COPY", raising=False)


def _pipelined_in_place_worker(make_in_place_worker, monkeypatch, mode, load_slots=8):
    """An in-place worker with ``ATOM_STORE_LOAD_PIPELINE=mode`` and the
    events its queued unpacks record."""
    _without_other_load_flags(monkeypatch)
    monkeypatch.setenv("ATOM_STORE_LOAD_PIPELINE", str(mode))
    worker, gpu, codec, stream = make_in_place_worker(
        save_slots=8, load_slots=load_slots
    )
    events = []
    monkeypatch.setattr(
        worker, "_record_done", lambda stream: _FakeDone(stream, events)
    )
    return worker, gpu, codec, stream, events


def _free_load_slots(worker):
    return len(worker._pool._free["load"])


@pytest.mark.parametrize("mode", [1, 2])
def test_pipelined_load_queues_unpacks_and_settles_their_slots(
    cluster, make_in_place_worker, monkeypatch, mode
):
    worker, gpu, codec, stream, events = _pipelined_in_place_worker(
        make_in_place_worker, monkeypatch, mode
    )
    # A quarter of the region per window: three queued while the fourth is got.
    assert worker._queued_unpack_limit(worker._pool) == 3
    worker._do_save_req(_save_req(42, 40))
    codec.calls.clear()
    destination = list(range(100, 110))
    load = _load_req(42, hbm=8, lmc=40, block_ids=destination)
    synced = stream.synchronized
    worker._do_load_req(load)

    assert gpu.calls == []
    unpacks = [call[1] for call in codec.calls if call[0] == "unpack"]
    assert unpacks == [[102, 103, 104, 105], [106, 107, 108, 109]]
    assert len(events) == 2  # one event per queued unpack, no fence per window
    if mode == 1:  # reported once the device ran both
        assert stream.synchronized - synced == 2
        assert not worker._pending_unpacks() and _free_load_slots(worker) == 8
    else:  # reported at enqueue; the slots wait
        assert stream.synchronized == synced
        assert len(worker._pending_unpacks()) == 2 and _free_load_slots(worker) == 4
    for chunk in range(1, 5):
        for half in range(2):
            source = 2 * chunk + half
            assert codec.kv[destination[source]] == _page_pattern(source)
    assert worker.get_finished().finished_loading == {load.load_operation}
    # Two more loads: never more queued than the region holds, no deadlock.
    for generation in (1, 2):
        again = _load_req(
            42, hbm=8, lmc=40, block_ids=destination, generation=generation
        )
        worker._do_load_req(again)
        assert worker.get_finished().finished_loading == {again.load_operation}
        assert len(worker._pending_unpacks()) <= 4
    pool = worker._pool
    before = len(pool_mod._UNSETTLED_ALLOCATIONS)
    worker.close()  # settles what is still queued before the pool closes
    assert len(pool_mod._UNSETTLED_ALLOCATIONS) == before
    assert all(not slot.leased for slot in pool._slots["load"])


@pytest.mark.parametrize("mode", [1, 2])
@pytest.mark.parametrize("load_slots", [1, 2, 3])
def test_pipelined_load_on_a_small_region_never_waits_on_its_own_slots(
    cluster, make_in_place_worker, monkeypatch, mode, load_slots
):
    # A region of fewer than four slots makes one-slot windows; a thread that
    # queued four of them would wait for a slot it holds itself.
    worker, _gpu, _codec, _stream, events = _pipelined_in_place_worker(
        make_in_place_worker, monkeypatch, mode, load_slots=load_slots
    )
    worker._do_save_req(_save_req(45, 40))
    load = _load_req(45, hbm=8, lmc=40, block_ids=list(range(100, 110)))
    loader = threading.Thread(target=worker._do_load_req, args=(load,), daemon=True)
    loader.start()
    loader.join(10)
    assert not loader.is_alive(), "the load waited on its own queued slots"
    assert len(events) == 4  # four one-slot windows, each queued
    assert len(worker._pending_unpacks()) <= load_slots
    assert worker.get_finished().finished_loading == {load.load_operation}


def test_queued_unpack_limit_is_the_threads_share_of_the_region(
    cluster, make_in_place_worker, monkeypatch
):
    worker, *_ = _pipelined_in_place_worker(make_in_place_worker, monkeypatch, 1)
    pool = worker._pool
    for threads, limit in ((1, 3), (2, 1), (3, 0), (8, 0)):
        monkeypatch.setattr(worker, "load_workers", threads)
        assert worker._queued_unpack_limit(pool) == limit
    monkeypatch.setattr(worker, "_load_pipeline", 0)
    monkeypatch.setattr(worker, "load_workers", 1)
    assert worker._queued_unpack_limit(pool) == 0


@pytest.mark.parametrize("mode", [1, 2])
def test_pipelined_load_that_fails_settles_its_queued_unpacks_first(
    cluster, make_in_place_worker, monkeypatch, mode
):
    worker, _gpu, _codec, _stream, events = _pipelined_in_place_worker(
        make_in_place_worker, monkeypatch, mode
    )
    worker._do_save_req(_save_req(43, 40))
    store = worker._client._store
    get = store.batch_get_into
    gets = []

    def second_get_misses(names, ptrs, sizes):
        gets.append(names)
        if len(gets) == 2:
            return [store_client.OBJECT_NOT_FOUND] * len(names)
        return get(names, ptrs, sizes)

    store.batch_get_into = second_get_misses
    load = _load_req(43, hbm=8, lmc=40, block_ids=list(range(100, 110)))
    worker._do_load_req(load)
    assert len(gets) == 2 and len(events) == 1
    assert all(event.done for event in events)  # waited for before the report
    assert not worker._pending_unpacks() and _free_load_slots(worker) == 8
    assert worker.get_finished().failed_loading == {load.load_operation}


@pytest.mark.parametrize("mode", [0, 1])
def test_load_looks_for_the_marker_per_get_unless_pipelined(
    cluster, make_in_place_worker, monkeypatch, mode
):
    worker, _gpu, _codec, _stream, _events = _pipelined_in_place_worker(
        make_in_place_worker, monkeypatch, mode
    )
    worker._do_save_req(_save_req(44, 40))
    store = worker._client._store

    def looks():
        return sum(
            c[0] == "exists" and c[1] == [keys.STORE_TAINT_KEY] for c in store.calls
        )

    def gets():
        return sum(c[0] == "get" for c in store.calls)

    looks0, gets0 = looks(), gets()
    load = _load_req(44, hbm=8, lmc=40, block_ids=list(range(100, 110)))
    worker._do_load_req(load)
    # Two windows, two gets; serial: a look before each and one after the
    # last, pipelined: one before the first and one after the last.
    assert gets() - gets0 == 2
    assert looks() - looks0 == (3 if mode == 0 else 2)
    assert worker.get_finished().finished_loading == {load.load_operation}


@pytest.mark.parametrize("raw", ["3", "-1"])
def test_load_pipeline_refuses_an_unknown_mode(cluster, monkeypatch, raw):
    _without_other_load_flags(monkeypatch)
    monkeypatch.setenv("ATOM_STORE_LOAD_PIPELINE", raw)
    with pytest.raises(ValueError, match="ATOM_STORE_LOAD_PIPELINE needs 0, 1 or 2"):
        MooncakeStoreOffloadConnector(_config())


@pytest.mark.parametrize("mode", ["1", "2"])
def test_load_pipeline_and_deferred_unpack_are_one_at_a_time(
    cluster, monkeypatch, mode
):
    """Both leave a load's unpacks queued on the forward stream, each with its
    own slot bookkeeping: setting both is refused, either alone is taken."""
    _without_other_load_flags(monkeypatch)
    monkeypatch.setenv("ATOM_STORE_LOAD_PIPELINE", mode)
    monkeypatch.setenv("ATOM_STORE_DEFER_UNPACK", "1")
    with pytest.raises(ValueError, match="cannot be set together"):
        MooncakeStoreOffloadConnector(_config())
    monkeypatch.setenv("ATOM_STORE_DEFER_UNPACK", "0")
    assert MooncakeStoreOffloadConnector(_config())._load_pipeline == int(mode)
    _without_other_load_flags(monkeypatch)
    monkeypatch.setenv("ATOM_STORE_LOAD_PIPELINE", "0")
    monkeypatch.setenv("ATOM_STORE_DEFER_UNPACK", "1")
    assert MooncakeStoreOffloadConnector(_config())._defer_unpack


def test_load_reported_at_enqueue_needs_the_forward_stream(cluster, monkeypatch):
    _without_other_load_flags(monkeypatch)
    monkeypatch.setenv("ATOM_STORE_LOAD_PIPELINE", "2")
    monkeypatch.setattr(
        MooncakeStoreOffloadConnector, "STAGES_ON_FORWARD_STREAM", False
    )
    with pytest.raises(ValueError, match="needs copies on the forward stream"):
        MooncakeStoreOffloadConnector(_config())
    monkeypatch.setattr(MooncakeStoreOffloadConnector, "STAGES_ON_FORWARD_STREAM", True)
    worker = MooncakeStoreOffloadConnector(_config())
    first, second = object(), object()
    worker.set_forward_stream(first)
    worker.set_forward_stream(first)
    with pytest.raises(RuntimeError, match="needs one forward stream"):
        worker.set_forward_stream(second)
    worker.close()


class _UnreadBlock:
    def __int__(self):
        raise AssertionError("a block outside the copied windows was read")


def test_in_place_copies_read_only_their_windows_blocks(cluster, make_in_place_worker):
    # The request carries the whole block table, which grows with the prompt;
    # a window converts its own blocks only. Chunk 0 is in HBM: its blocks
    # are in no window.
    worker, _gpu, codec, _stream = make_in_place_worker(save_slots=8, load_slots=8)
    worker._do_save_req(_save_req(47, 40))
    codec.calls.clear()
    destination = [_UnreadBlock(), _UnreadBlock(), *range(102, 110)]
    load = _load_req(47, hbm=8, lmc=40, block_ids=destination)
    worker._do_load_req(load)

    unpacks = [call[1] for call in codec.calls if call[0] == "unpack"]
    assert unpacks == [[102, 103, 104, 105], [106, 107, 108, 109]]
    assert worker.get_finished().finished_loading == {load.load_operation}


def test_scattered_slots_fall_back_to_the_staging_copy(cluster, make_in_place_worker):
    worker, gpu, codec, _stream = make_in_place_worker(save_slots=16)
    gpu.pattern = staticmethod(_page_pattern)
    pool = worker._pool
    # Quarantine every odd slot: 8 usable slots give windows of two, and no two
    # free slots are adjacent, so a window is two scattered slots.
    slots = pool.acquire("save", 16)
    pool.release([slot for slot in slots if slot.index % 2 == 0])
    pool.quarantine([slot for slot in slots if slot.index % 2], reason="test")
    request = _save_req(43, 32)
    worker._do_save_req(request)

    assert not [call for call in codec.calls if call[0] == "pack"]
    assert gpu.calls == [("from", [16, 24]), ("from", [0, 8])]
    objects = cluster.objects[MASTER]
    for index in range(4):
        expected = _page_pattern(2 * index) + _page_pattern(2 * index + 1)
        assert objects[_key(request.chunk_hashes, index)] == expected
    assert _store(request.save_operation) in worker.get_finished().connector_completions


def test_in_place_pack_failure_claims_nothing(cluster, make_in_place_worker, save_mode):
    worker, _gpu, codec, _stream = make_in_place_worker()
    codec.fail = True
    request = _save_req(44, 16)
    if save_mode == "pipelined":
        pytest.skip("the pipelined save drains instead: see the next test")
    with pytest.raises(RuntimeError, match="pack failed"):
        worker._do_save_req(request)
    completions = worker.get_finished().connector_completions
    assert not any(
        completion.channel == DENSE_PAGE_SOURCE_QUIESCENT_CHANNEL
        for completion in completions
    )
    assert worker._pool.quarantined("save") == 0  # the fence held: released


@pytest.mark.parametrize("fence_fails", [False, True])
def test_a_pipelined_in_place_pack_failure_claims_after_a_fence(
    cluster, make_in_place_worker, save_mode, monkeypatch, fence_fails
):
    if save_mode == "serial":
        pytest.skip("the serial save raises: see the test above")
    worker, _gpu, codec, _stream = make_in_place_worker()
    codec.fail = True

    def fence(device):
        if fence_fails:
            raise RuntimeError("fence failed")

    monkeypatch.setattr(store_worker_mod, "_synchronize", fence)
    request = _save_req(46, 16)
    operation = request.save_operation
    worker._do_save_req(request)  # drained, not raised
    completions = worker.get_finished().connector_completions
    assert _store(operation, False) in completions
    if fence_fails:  # nothing proves the source idle: no claim at all
        assert not any(
            completion.channel
            in (DENSE_PAGE_SOURCE_QUIESCENT_CHANNEL, DENSE_PAGE_SOURCE_SAFE_CHANNEL)
            for completion in completions
        )
    else:  # the fence held: quiescent, and both unread chunks safe
        assert _quiescent(operation) in completions
        assert {_safe(operation, index) for index in range(2)} <= completions


def test_in_place_save_failure_reports_each_chunk_once(cluster, make_in_place_worker):
    worker, _gpu, _codec, _stream = make_in_place_worker(save_slots=8)
    request = _save_req(45, 40)
    operation = request.save_operation
    store = cluster.store_of(MASTER)
    # Windows [3,5), [1,3), [0,1): the second one's put fails.
    store.put_codes[_key(request.chunk_hashes, 2)] = store_client.NO_AVAILABLE_HANDLE
    worker._do_save_req(request)
    completions = worker.get_finished().connector_completions
    safe = [c for c in completions if c.channel == DENSE_PAGE_SOURCE_SAFE_CHANNEL]
    assert sorted(safe, key=lambda c: c.operation_id.ranges) == [
        _safe(operation, index) for index in range(5)
    ]
    assert _store(operation, False) in completions
    assert _quiescent(operation) in completions


def test_mixed_windows_report_the_same_chunks(
    cluster, make_in_place_worker, monkeypatch
):
    worker, gpu, codec, _stream = make_in_place_worker(save_slots=8)
    gpu.pattern = staticmethod(_page_pattern)
    pool = worker._pool
    # The first window [2,4) is one run; the second [0,2) is handed out as if
    # scattered, so it takes the staging copy.
    view = pool.contiguous_view
    calls = []

    def first_only(slots):
        calls.append(len(slots))
        return view(slots) if len(calls) == 1 else None

    monkeypatch.setattr(pool, "contiguous_view", first_only)
    request = _save_req(46, 32)
    operation = request.save_operation
    worker._do_save_req(request)
    assert [call[1] for call in codec.calls if call[0] == "pack"] == [[4, 5, 6, 7]]
    assert gpu.calls == [("from", [0, 8])]
    completions = worker.get_finished().connector_completions
    assert completions == {
        _store(operation),
        _quiescent(operation),
        *(_safe(operation, index) for index in range(4)),
    }
    objects = cluster.objects[MASTER]
    for index in range(4):
        expected = _page_pattern(2 * index) + _page_pattern(2 * index + 1)
        assert objects[_key(request.chunk_hashes, index)] == expected


def test_the_dense_codec_id_is_unchanged_and_v41_has_its_own():
    from types import SimpleNamespace

    dense = SimpleNamespace(hf_config=SimpleNamespace(model_type="llama"))
    v41 = SimpleNamespace(hf_config=SimpleNamespace(model_type="deepseek_v41"))
    assert (
        mooncake_codec_id(dense) == "dense-opaque-block-v1"
    )  # stored entries stay valid
    assert mooncake_codec_id(v41) == "v41-replay-page-v1"


def test_an_answer_taken_late_is_as_old_as_its_store_query(cluster):
    """The asynchronous lookup answered long before admission took the answer:
    its read lease ran from the query, so the load renews it before dispatch."""
    scheduler = MooncakeStoreOffloadScheduler(_config("kv_consumer"))
    scheduler._min_load_tokens = 0
    seq = _seq(61, 40)
    sid = str(seq.id)
    client = scheduler._lookup_client
    assert client.submit(seq, sid)
    _wait_store_answer(client, sid)
    assert client.answered(sid)
    client.asked_at[sid] = time.monotonic() - 5.0  # answered 5 s ago
    scheduler._fresh_tier_lookup(seq, sid)
    assert time.monotonic() - scheduler._looked_up_at[sid] >= 5.0
    renewed = []
    client.renew = lambda *args: renewed.append(args) or 0
    spec = LoadSpec(hbm_cached_tokens=0, lmcache_cached_tokens=16, can_load=True)
    scheduler._ensure_lookup_pin(seq, sid, spec)
    assert renewed  # an old answer is confirmed again before the get
    scheduler.close()


@pytest.fixture(autouse=True)
def _synthetic_stream_operation_completion(monkeypatch):
    # Synthetic CPU streams model completion via synchronize(). Real streams
    # keep the actual event fence; its ordering has dedicated contract tests.
    from atom.kv_transfer.offload import atom_lmcache_staging as staging

    original = staging.fence_submitted_work

    def complete(stream):
        if hasattr(stream, "cuda_stream"):
            return original(stream)
        return stream.synchronize()

    monkeypatch.setattr(staging, "fence_submitted_work", complete)


def test_v41_architecture_alias_and_codec_identity():
    from atom.kv_transfer.offload.mooncake_store.layouts import (
        REPLAY_PAGE_CODEC_ID,
        mooncake_codec_id,
    )

    config = _config()
    dense = keys.store_namespace(config, CHUNK)
    config.hf_config.model_type = "deepseek_v41"
    config.enable_encoder_swa_bounded_replay = True
    assert mooncake_codec_id(config) == REPLAY_PAGE_CODEC_ID
    assert keys.store_namespace(config, CHUNK) != dense


@pytest.mark.parametrize("blocks", [None, 0, -1])
def test_pure_page_codec_rejects_missing_or_invalid_count(blocks):
    from atom.kv_transfer.offload.page_codec import pure_page_codec

    with pytest.raises(ValueError, match="positive num_blocks"):
        pure_page_codec(SimpleNamespace(block_regions=[object()]), blocks)


def test_pure_page_codec_rejects_missing_fused_staging(monkeypatch):
    from atom.kv_transfer.offload import page_codec

    monkeypatch.setattr(
        page_codec,
        "DSV4PageSlotCodec",
        lambda **kw: SimpleNamespace(has_fused_chunk_major_staging=False),
    )
    with pytest.raises(RuntimeError, match="fused chunk-major PAGE"):
        page_codec.pure_page_codec(
            SimpleNamespace(
                block_regions=[object()],
                block_tensor_views=[SimpleNamespace(device=torch.device("cpu"))],
            ),
            8,
        )


def test_plain_v4_is_refused_before_weights_load():
    """Plain DeepSeek-V4 resolves to the "hybrid" layout, which the Store does
    not move: refused at construction, not at registration. (V4.1 without
    bounded replay is the model's own runtime gate.)"""
    plain_v4 = _config()
    plain_v4.hf_config.compress_ratios = [4, 128]
    with pytest.raises(ValueError, match="resolves to 'hybrid'"):
        check_engine_compatibility(parse_mooncake_store_config(_extra()), plain_v4)


@pytest.mark.parametrize(
    "model_type", ["deepseek_v41", "deepseek_v41_text", "deepseek_v41_dspark"]
)
def test_every_v41_spelling_is_admitted_with_bounded_replay(model_type):
    from atom.kv_transfer.offload.mooncake_store.layouts import (
        REPLAY_PAGE_CODEC_ID,
        mooncake_codec_id,
    )

    config = _config()
    config.hf_config.model_type = model_type
    config.hf_config.compress_ratios = [4, 128]
    config.enable_encoder_swa_bounded_replay = True
    check_engine_compatibility(parse_mooncake_store_config(_extra()), config)
    assert mooncake_codec_id(config) == REPLAY_PAGE_CODEC_ID


def test_store_reads_the_region_map_only_on_a_page_layout():
    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

    store = {"kv_connector": "mooncake_store", "kv_role": "offload"}
    dense = _config(kv_transfer_config=store)
    assert not KVConnectorFactory.topology_reads_block_regions(dense)
    v41 = _config(kv_transfer_config=store)
    v41.hf_config.model_type = "deepseek_v41"
    assert KVConnectorFactory.topology_reads_block_regions(v41)


@pytest.mark.parametrize("model_type", ["minimax_m3", "minimax_m3_vl"])
def test_m3_store_codec_includes_all_page_planes(model_type, monkeypatch):
    from atom.kv_transfer.disaggregation.page_region import page_region
    from atom.kv_transfer.disaggregation.types import KVTransferTensors
    from atom.kv_transfer.offload.hybrid.dsv4.codec import DSV4PageSlotCodec
    from atom.kv_transfer.offload.mooncake_store.layouts import build_mooncake_codec

    # Exercise real PAGE geometry on CPU; GPU capability refusal is tested
    # separately in test_m3_offload_codec.py.
    monkeypatch.setattr(
        DSV4PageSlotCodec, "has_fused_chunk_major_staging", property(lambda _: True)
    )
    config = _config()
    config.hf_config.model_type = model_type
    check_engine_compatibility(parse_mooncake_store_config(_extra()), config)
    fields = {
        name: torch.zeros((4, width), dtype=torch.uint8)
        for name, width in [
            ("k", 2048),
            ("v", 2048),
            ("k_scale", 64),
            ("v_scale", 64),
            ("index", 144),
            ("draft", 2048),
        ]
    }
    transfer = KVTransferTensors(
        pages=[page_region(t, semantic_role=f"m3.{name}") for name, t in fields.items()]
    )
    transfer.set_block_count(4)
    codec = build_mooncake_codec(
        config, {}, transfer, 4, permit_per_request_state=False
    )
    assert codec.bytes_per_block == sum(t.shape[1] for t in fields.values())
    for bad in (None, KVTransferTensors()):
        with pytest.raises(ValueError, match="non-empty block_regions"):
            build_mooncake_codec(config, {}, bad, 4, permit_per_request_state=False)


def test_m3_store_namespace_separates_complete_pages_from_dense_codec(monkeypatch):
    config = _config()
    config.hf_config.model_type = "minimax_m3_vl"
    # Even with an identical page namespace, a legacy dense object must not
    # be interpreted as complete M3 PAGE bytes containing the index cache.
    monkeypatch.setattr(offcfg, "build_page_namespace", lambda *args: "same-page")
    m3_namespace = keys.store_namespace(config, CHUNK)
    monkeypatch.setattr(offcfg, "select_offload_layout", lambda _: "dense")
    assert keys.store_namespace(config, CHUNK) != m3_namespace


@pytest.mark.parametrize("layout", ["dense", "m3"])
def test_store_codec_version_changes_only_its_own_namespace(monkeypatch, layout):
    from atom.kv_transfer.offload.hybrid.m3 import codec as m3_codec
    from atom.kv_transfer.offload.kv_store import layouts

    config = _config()
    monkeypatch.setattr(offcfg, "select_offload_layout", lambda _: layout)
    namespace = keys.store_namespace(config, CHUNK)
    if layout == "m3":
        own = (m3_codec, "M3_CODEC_ID")
        other = (layouts, "DENSE_CODEC_ID")
    else:
        own = (layouts, "DENSE_CODEC_ID")
        other = (m3_codec, "M3_CODEC_ID")
    monkeypatch.setattr(*other, "other-codec-next-version")
    assert keys.store_namespace(config, CHUNK) == namespace
    monkeypatch.setattr(*own, "own-codec-next-version")
    assert keys.store_namespace(config, CHUNK) != namespace


@pytest.mark.parametrize("ring", [False, True], ids=["pages", "ring"])
def test_m3_keeps_a_draft_window_in_its_own_store_namespace(monkeypatch, ring):
    """Kept as state, the draft's window drops its PAGE regions from the bytes,
    so a ring and a paged server never read each other's objects."""
    from types import SimpleNamespace

    from atom.kv_transfer.offload.hybrid.m3 import codec as m3_codec

    config = _config()
    config.hf_config.model_type = "minimax_m3_vl"
    draft = SimpleNamespace(
        architectures=["DSparkMiniMaxDraftModel"], sliding_window=4096
    )
    config.speculative_config = SimpleNamespace(
        draft_model_hf_config=draft, num_speculative_tokens=7
    )
    config.kv_cache_block_size = 128
    config.dspark = SimpleNamespace(draft_window_state=ring)
    monkeypatch.setattr(offcfg, "build_page_namespace", lambda *args: "same-page")
    namespace = keys.store_namespace(config, CHUNK)
    assert mooncake_codec_id(config) == (
        m3_codec.M3_STATE_CODEC_ID if ring else m3_codec.M3_CODEC_ID
    )
    config.dspark.draft_window_state = not ring
    assert keys.store_namespace(config, CHUNK) != namespace


def test_a_prompt_too_short_to_load_is_neither_asked_about_nor_waited_for(cluster):
    """Such a lookup could not change what is loaded; submitted, it would park the
    request for the defer window and hold the single query worker."""
    scheduler = MooncakeStoreOffloadScheduler(_config())
    assert scheduler._min_load_tokens == 512
    seq = Sequence(list(range(100)), BLOCK, sampling_params=SamplingParams())
    scheduler.offer_lookups([seq])
    scheduler.prefetch_lookups([seq])
    assert not scheduler._lookup_client.pending_ids()
    assert not scheduler.lookup_pending(seq)
    scheduler.close()


def test_only_admission_starts_a_requests_lookup_defer_window(cluster, monkeypatch):
    """The early-load scan and the prefillable-work probe run every tick; a
    request that sat in their reach while its lookup queued behind the single
    worker must still get its whole window when admission reaches it."""

    class QueuedLookup:
        def is_pending(self, sid):
            return True

        def poll(self, sid):
            return False

        def answered(self, sid):
            return False

    monkeypatch.setenv("OFFLOAD_MIN_LOAD_TOKENS", "0")
    engine = Scheduler(
        MockConfig(
            num_kvcache_blocks=40,
            max_model_len=128,
            max_num_batched_tokens=128,
            enable_prefix_caching=True,
        )
    )
    offload = MooncakeStoreOffloadScheduler(_config("offload"))
    offload._min_load_tokens = 0
    offload._lookup_client = QueuedLookup()
    offload.bind_block_manager(engine.block_manager)
    engine.kv_connector = offload
    seq = Sequence(list(range(64)), BLOCK, sampling_params=SamplingParams())
    engine.add(seq)
    for _ in range(5):
        engine._early_load_tier_prefixes()
        engine._head_waits_on_tier_lookup(seq)
    assert not offload._lookup_defer_since
    assert offload.lookup_pending(seq)  # admission's call opens the window
    assert str(seq.id) in offload._lookup_defer_since


def test_pool_strided_view_preserves_alignment_gaps(cluster):
    pool = TransferSlotPool(
        device="cpu",
        chunk_bytes=739840,
        save_bytes=4 * 741376,
        load_bytes=4 * 741376,
        client=_client(),
    )
    slots = pool.acquire("load", 4)
    assert pool.slot_stride == 741376
    assert pool.contiguous_view(slots) is None
    view = pool.strided_view(slots)
    assert view.data_ptr() == slots[0].ptr
    assert view.numel() == 3 * 741376 + 739840
    assert pool.strided_view([slots[0], slots[2]]) is None
    assert pool.strided_view(list(reversed(slots))) is None
    pool.release(slots)
    pool.close()


@pytest.mark.parametrize("flag", [True, False, None])
def test_scheduler_binds_the_cancelling_abort_only_for_such_a_connector(
    monkeypatch, flag
):
    import atom.utils.forward_context as fc

    connector = (
        None
        if flag is None
        else SimpleNamespace(
            cancels_undispatched_loads=flag,
            # Keeps ATOM's own pool, as `KVConnectorSchedulerBase` does.
            make_block_pool=lambda *args, **kwargs: None,
        )
    )
    monkeypatch.setattr(fc, "get_kvconnector", lambda role, config: connector)
    engine = Scheduler(MockConfig(num_kvcache_blocks=8, max_model_len=64))
    # Without such a connector the abort path is the class's method, not a wrapper.
    assert ("_finish_rejected_waiting" in vars(engine)) is bool(flag)


# -- local segment (mooncake_store.local_segment_gib) ---------------------------


def _local_segment_config(**extra):
    return parse_mooncake_store_config(
        {
            "kv_connector_extra_config": {
                "mooncake_store.master": MASTER,
                "mooncake_store.metadata": METADATA,
                "mooncake_store.local_hostname": "10.0.0.2",
                "mooncake_store.protocol": "hip",
                **extra,
            }
        }
    )


def test_config_local_segment_defaults_off_and_accepts_gib():
    assert _local_segment_config().local_segment_bytes == 0
    cfg = _local_segment_config(**{"mooncake_store.local_segment_gib": 200})
    assert (cfg.protocol, cfg.local_segment_gib, cfg.local_segment_bytes) == (
        "hip",
        200,
        200 << 30,
    )
    with pytest.raises(ValueError):
        _local_segment_config(**{"mooncake_store.local_segment_gib": -1})


class _SegmentStore:
    """Just what a client with a local segment calls on its store."""

    def __init__(self, mount_rc=0):
        self.mount_rc = mount_rc
        self.calls: list[tuple] = []
        self.configs: list = []

    def setup(self, *args):
        self.calls.append(("setup", args))
        return 0

    def mount_segment(self, ptr, nbytes, protocol):
        self.calls.append(("mount", ptr, nbytes, protocol))
        return {
            "ret": self.mount_rc,
            "segment_ids": ["seg-1"] if not self.mount_rc else [],
        }

    def get_hostname(self):
        return "10.0.0.2:15000"

    def batch_put_from(self, keys, ptrs, sizes, config=None):
        self.configs.append(config)
        return [0] * len(keys)

    def unmount_segment(self, segment_ids):
        self.calls.append(("unmount", list(segment_ids)))
        return 0

    def close(self):
        self.calls.append(("close",))
        return 0


def _local_segment_client(monkeypatch, store, nbytes=4 << 20):
    monkeypatch.delenv("MC_STORE_MEMCPY", raising=False)
    monkeypatch.setattr(store_client, "_new_distributed_store", lambda: store)
    monkeypatch.setattr(
        store_client, "_alloc_pinned", lambda n: (bytearray(16), 0x7F0000000000)
    )
    monkeypatch.setattr(
        store_client,
        "_new_replicate_config",
        lambda group_ids: SimpleNamespace(group_ids=list(group_ids)),
    )
    return store_client.MooncakeStoreClient(
        local_hostname="10.0.0.2",
        metadata_server=METADATA,
        master_server_addr=MASTER,
        protocol="hip",
        rdma_devices="",
        local_segment_bytes=nbytes,
    )


def test_client_mounts_a_local_segment_and_puts_prefer_it(monkeypatch):
    store = _SegmentStore()
    client = _local_segment_client(monkeypatch, store)
    assert ("mount", 0x7F0000000000, 4 << 20, "hip") in store.calls
    assert client.preferred_segment == "10.0.0.2:15000"
    # Read at setup: the local copy of a replica in this process's segment.
    assert store_client.os.environ["MC_STORE_MEMCPY"] == "1"
    assert client.put(["k0"], [0x1000], [8], group_ids=["g0"]) == [0]
    assert store.configs[-1].preferred_segment == "10.0.0.2:15000"
    assert store.configs[-1].group_ids == ["g0"]
    client.close()
    assert store.calls[-2:] == [("unmount", ["seg-1"]), ("close",)]
    assert client.preferred_segment is None


def test_client_without_a_local_segment_keeps_puts_unpreferred(monkeypatch):
    store = _SegmentStore()
    client = _local_segment_client(monkeypatch, store, nbytes=0)
    assert not any(call[0] == "mount" for call in store.calls)
    assert "MC_STORE_MEMCPY" not in store_client.os.environ
    client.put(["k0"], [0x1000], [8], group_ids=["g0"])
    assert not hasattr(store.configs[-1], "preferred_segment")


def test_client_refused_local_segment_closes_and_raises(monkeypatch):
    store = _SegmentStore(mount_rc=-600)
    with pytest.raises(RuntimeError, match="local segment"):
        _local_segment_client(monkeypatch, store)
    assert store.calls[-1] == ("close",)


# --- the deferred in-place unpack (ATOM_STORE_DEFER_UNPACK) ---------------------


@pytest.fixture
def deferred_events(monkeypatch):
    """torch.cuda.Event over synthetic streams: completes when told to, after
    ``after`` queries (a GPU that gets there slowly), or on synchronize()."""
    events = []

    class Event:
        def __init__(self, **_):
            self.stream = None
            self.done = False
            self.waits = 0
            self.after = None
            self.queries = 0
            events.append(self)

        def record(self, stream):
            self.stream = stream

        def query(self):
            self.queries += 1
            if self.after is not None and self.queries >= self.after:
                self.done = True
            return self.done

        def synchronize(self):
            self.waits += 1
            self.done = True

    monkeypatch.setattr(torch.cuda, "Event", Event)
    return events


def _defer(worker, stream):
    worker._defer_unpack = True
    worker._model_stream = stream


def _unpacks(codec):
    return [call[1] for call in codec.calls if call[0] == "unpack"]


def test_deferred_unpack_reports_without_a_fence_and_holds_its_slots(
    cluster, make_in_place_worker, deferred_events
):
    worker, gpu, codec, stream = make_in_place_worker(save_slots=8, load_slots=8)
    worker._do_save_req(_save_req(42, 40))
    codec.calls.clear()
    _defer(worker, stream)
    destination = list(range(100, 110))
    load = _load_req(42, hbm=8, lmc=40, block_ids=destination)
    synced = stream.synchronized
    free = worker._pool.free_count("load")
    worker._do_load_req(load)

    assert gpu.calls == []
    assert _unpacks(codec) == [[102, 103, 104, 105], [106, 107, 108, 109]]
    # No host fence: each window records one event on the forward's stream.
    assert stream.synchronized == synced
    assert [event.stream for event in deferred_events] == [stream, stream]
    assert all(event.waits == 0 for event in deferred_events)
    # Reported done while the slots still wait for their events.
    output = worker.get_finished()
    assert output.finished_loading == {load.load_operation}
    assert output.failed_loading == set()
    assert worker._pool.free_count("load") == free - 4
    for chunk in range(1, 5):
        for half in range(2):
            source = 2 * chunk + half
            assert codec.kv[destination[source]] == _page_pattern(source)
    # An unfinished event keeps its slots; a finished one returns them.
    deferred_events[0].done = True
    worker._reap_deferred()
    assert worker._pool.free_count("load") == free - 2
    deferred_events[1].done = True
    worker._reap_deferred()
    assert worker._pool.free_count("load") == free
    assert not worker._deferred
    assert worker._unpack_stats.windows == 2
    assert worker._unpack_stats.fence_ms == 0.0


def test_deferred_unpack_writes_what_the_fenced_unpack_writes(
    cluster, make_in_place_worker, deferred_events
):
    kv = []
    for defer in (False, True):
        worker, _gpu, codec, stream = make_in_place_worker(save_slots=8, load_slots=8)
        worker._do_save_req(_save_req(7, 40))
        if defer:
            _defer(worker, stream)
        destination = list(range(200, 210))
        worker._do_load_req(_load_req(7, hbm=8, lmc=40, block_ids=destination))
        assert worker.get_finished().failed_loading == set()
        kv.append({block: codec.kv[block] for block in destination[2:]})
    assert kv[0] == kv[1]


def _fill_load_region(worker, stream, monkeypatch, req_id=1):
    """Four one-chunk windows deferred into a four-slot load region (the
    share check off), none of them finished: the region is full."""
    monkeypatch.setattr(store_worker_mod, "_DEFER_UNPACK_MAX_FRAC", 1.0)
    worker._do_save_req(_save_req(req_id, 40))
    _defer(worker, stream)
    first = _load_req(req_id, hbm=8, lmc=40, block_ids=list(range(100, 110)))
    worker._do_load_req(first)
    assert worker._pool.free_count("load") == 0
    assert len(worker._deferred) == 4
    return first


def test_deferred_windows_keep_to_their_share_of_the_load_region(
    cluster, make_in_place_worker, deferred_events
):
    worker, _gpu, codec, stream = make_in_place_worker(save_slots=8, load_slots=4)
    worker._do_save_req(_save_req(1, 40))
    worker._do_save_req(_save_req(2, 16))
    _defer(worker, stream)
    synced = stream.synchronized
    first = _load_req(1, hbm=8, lmc=40, block_ids=list(range(100, 110)))
    worker._do_load_req(first)
    # One chunk per window: three of four slots may stay deferred (0.75), the
    # fourth window is unpacked with a fence and its slot is free again.
    assert len(worker._deferred) == 3 and len(deferred_events) == 3
    assert stream.synchronized == synced + 1
    assert worker._unpack_stats.over_cap == 1
    assert worker._pool.free_count("load") == 1
    for source in range(2, 10):
        assert codec.kv[100 + source] == _page_pattern(source)
    # The GPU has run none of them: the next load still never waits for one.
    second = _load_req(2, hbm=8, lmc=16, block_ids=list(range(300, 304)))
    worker._do_load_req(second)
    assert all(event.waits == 0 and not event.done for event in deferred_events)
    assert worker._unpack_stats.reap_waits == 0
    assert worker._unpack_stats.over_cap == 2
    output = worker.get_finished()
    assert output.finished_loading == {first.load_operation, second.load_operation}
    assert output.failed_loading == set()
    for event in deferred_events:
        event.done = True
    worker._reap_deferred()
    assert worker._pool.free_count("load") == 4


def test_windows_that_ran_during_a_get_leave_the_deferred_share_first(
    cluster, make_in_place_worker, deferred_events, monkeypatch
):
    """Deferred windows whose kernels ran while a get was out hold no share of
    the region: the next window is deferred, not fenced behind the forward."""
    worker, _gpu, _codec, stream = make_in_place_worker(save_slots=8, load_slots=4)
    worker._do_save_req(_save_req(1, 40))
    worker._do_save_req(_save_req(2, 16))
    _defer(worker, stream)
    first = _load_req(1, hbm=8, lmc=40, block_ids=list(range(100, 110)))
    worker._do_load_req(first)
    assert len(worker._deferred) == 3 and worker._unpack_stats.over_cap == 1
    get = worker._get_chunks

    def get_while_they_run(*args):
        for event in deferred_events:
            event.done = True
        return get(*args)

    monkeypatch.setattr(worker, "_get_chunks", get_while_they_run)
    synced = stream.synchronized
    second = _load_req(2, hbm=8, lmc=16, block_ids=list(range(300, 304)))
    worker._do_load_req(second)
    assert worker._unpack_stats.over_cap == 1
    assert len(worker._deferred) == 1 and stream.synchronized == synced
    assert worker.get_finished().finished_loading == {
        first.load_operation,
        second.load_operation,
    }


def test_a_full_load_region_takes_any_finished_window_not_the_oldest(
    cluster, make_in_place_worker, deferred_events, monkeypatch
):
    worker, _gpu, _codec, stream = make_in_place_worker(save_slots=8, load_slots=4)
    first = _fill_load_region(worker, stream, monkeypatch)
    worker._do_save_req(_save_req(2, 16))
    # The third window finished, the oldest never does.
    deferred_events[2].done = True
    second = _load_req(2, hbm=8, lmc=16, block_ids=list(range(300, 304)))
    worker._do_load_req(second)
    assert all(event.waits == 0 for event in deferred_events)
    assert worker._unpack_stats.reap_waits == 0
    # It went in the finished window's slot, still deferred.
    assert [entry.slots[0].index for entry in worker._deferred] == [0, 1, 3, 2]
    output = worker.get_finished()
    assert output.finished_loading == {first.load_operation, second.load_operation}


def test_a_load_polls_slow_events_instead_of_blocking_on_the_oldest(
    cluster, make_in_place_worker, deferred_events, monkeypatch
):
    """The starvation of the c384 run: every load slot held by deferred
    windows the GPU has not reached. The load waits, but on no one event: it
    takes the first window that finishes, here the second (out of order)."""
    monkeypatch.setattr(store_worker_mod, "_DEFER_UNPACK_POLL_S", 0.001)
    worker, _gpu, _codec, stream = make_in_place_worker(save_slots=8, load_slots=4)
    first = _fill_load_region(worker, stream, monkeypatch)
    worker._do_save_req(_save_req(2, 16))
    queried = deferred_events[1].queries
    deferred_events[1].after = queried + 4  # the GPU gets there a few polls on
    second = _load_req(2, hbm=8, lmc=16, block_ids=list(range(300, 304)))
    worker._do_load_req(second)
    assert all(event.waits == 0 for event in deferred_events)
    assert not deferred_events[0].done
    assert deferred_events[1].done
    stats = worker._unpack_stats
    assert stats.reap_waits == 1 and stats.reap_wait_ms > 0
    output = worker.get_finished()
    assert output.finished_loading == {first.load_operation, second.load_operation}


def test_a_waiting_load_reaps_windows_no_other_load_reaps(
    cluster, make_in_place_worker, deferred_events, monkeypatch
):
    """Before, a thread past its check slept in ``pool.acquire`` until some
    other load reaped; with none coming, finished windows held its slots."""
    worker, _gpu, _codec, stream = make_in_place_worker(save_slots=8, load_slots=4)
    _fill_load_region(worker, stream, monkeypatch)
    got = []
    waiter = threading.Thread(
        target=lambda: got.append(worker._acquire_load_slots(worker._pool, 2))
    )
    waiter.start()
    time.sleep(0.02)
    assert not got  # all four slots still unfinished
    deferred_events[0].done = deferred_events[1].done = True
    waiter.join(timeout=5)
    assert not waiter.is_alive()
    assert [slot.index for slot in got[0]] == [0, 1]
    assert all(event.waits == 0 for event in deferred_events)
    worker._pool.release(got[0])


def test_a_deferred_load_takes_scattered_slots_at_once(
    cluster, make_in_place_worker, deferred_events, monkeypatch
):
    """Scattered slots are unpacked in place a run at a time (`_unpack_runs`),
    so a load no longer holds out for a run: the first two finished windows'
    slots, 0 and 2, are taken as they are, with no wait."""
    worker, _gpu, _codec, stream = make_in_place_worker(save_slots=8, load_slots=4)
    _fill_load_region(worker, stream, monkeypatch)
    pool = worker._pool
    deferred_events[0].done = deferred_events[2].done = True
    slots = worker._acquire_load_slots(pool, 2)
    assert [slot.index for slot in slots] == [0, 2]
    assert pool.contiguous_view(slots) is None
    assert [[slot.index for slot in run] for run in pool.runs(slots)] == [[0], [2]]
    assert worker._unpack_stats.reap_waits == 0
    assert not deferred_events[1].done and deferred_events[1].waits == 0
    pool.release(slots)


def test_a_fenced_window_waits_for_a_deferred_unpack_into_its_blocks(
    cluster, make_in_place_worker, deferred_events, monkeypatch
):
    """A block freed while its deferred unpack is still queued and handed to
    another request: the fenced copy into it is not ordered after that
    unpack on the forward's stream, so it waits for that one window."""
    worker, _gpu, codec, stream = make_in_place_worker(save_slots=8, load_slots=8)
    monkeypatch.setattr(store_worker_mod, "_DEFER_UNPACK_MAX_FRAC", 1.0)
    worker._do_save_req(_save_req(1, 40))
    worker._do_save_req(_save_req(2, 40))
    _defer(worker, stream)
    worker._do_load_req(_load_req(1, hbm=8, lmc=40, block_ids=list(range(100, 110))))
    assert [sorted(entry.blocks) for entry in worker._deferred] == [
        [102, 103, 104, 105],
        [106, 107, 108, 109],
    ]
    monkeypatch.setattr(store_worker_mod, "_DEFER_UNPACK_MAX_FRAC", 0.0)
    # Blocks 106..109 handed out again (the first request aborted).
    reused = [200, 201, 202, 203, 204, 205, 106, 107, 108, 109]
    worker._do_load_req(_load_req(2, hbm=8, lmc=40, block_ids=reused))
    assert [event.waits for event in deferred_events] == [0, 1]
    assert worker._unpack_stats.over_cap == 2
    for source in range(2, 10):
        assert codec.kv[reused[source]] == _page_pattern(source)


def test_try_acquire_and_wait_for_release(cluster):
    pool = TransferSlotPool(
        device="cpu",
        chunk_bytes=SLOT,
        save_bytes=SLOT,
        load_bytes=4 * SLOT,
        client=_client(),
    )
    held = pool.try_acquire("load", 4)
    assert [slot.index for slot in held] == [0, 1, 2, 3]
    assert pool.try_acquire("load", 1) is None
    pool.release([held[0], held[2]])
    assert pool.try_acquire("load", 2, run_only=True) is None
    scattered = pool.try_acquire("load", 2)
    assert [slot.index for slot in scattered] == [0, 2]
    pool.release(scattered)
    assert pool.wait_for_release(0.01) is False
    releaser = threading.Timer(0.02, lambda: pool.release([held[1]]))
    releaser.start()
    assert pool.wait_for_release(5.0) is True
    releaser.join()
    run = pool.try_acquire("load", 2, run_only=True)
    assert [slot.index for slot in run] == [0, 1]
    pool.release(run + [held[3]])
    assert pool.free_count("load") == 4
    with pytest.raises(ValueError):
        pool.try_acquire("load", 5)
    pool.close()


def test_a_forward_on_another_stream_waits_for_deferred_unpacks(
    cluster, make_in_place_worker, deferred_events
):
    worker, _gpu, _codec, stream = make_in_place_worker(save_slots=8, load_slots=8)
    worker._do_save_req(_save_req(3, 40))
    _defer(worker, stream)
    worker._do_load_req(_load_req(3, hbm=8, lmc=40, block_ids=list(range(100, 110))))
    pending = list(deferred_events)
    deferred_events[0].done = True
    worker._reap_deferred()
    other = FakeStream()
    worker.set_forward_stream(other)
    # Only the one still in flight: the settled one already ran.
    assert other.waited == pending[1:]
    assert worker._model_stream is other
    # The same stream again waits for nothing.
    worker.set_forward_stream(other)
    assert other.waited == pending[1:]


def test_the_fenced_unpack_ignores_a_stream_switch(cluster, make_in_place_worker):
    worker, _gpu, _codec, stream = make_in_place_worker()
    worker._model_stream = stream
    other = FakeStream()
    worker.set_forward_stream(other)
    assert other.waited == [] and worker._model_stream is other


def test_close_settles_deferred_unpacks(cluster, make_in_place_worker, deferred_events):
    worker, _gpu, _codec, stream = make_in_place_worker(save_slots=8, load_slots=8)
    worker._do_save_req(_save_req(4, 40))
    _defer(worker, stream)
    worker._do_load_req(_load_req(4, hbm=8, lmc=40, block_ids=list(range(100, 110))))
    pool = worker._pool
    assert pool.free_count("load") == 4
    worker._drain_deferred()
    assert all(event.waits == 1 for event in deferred_events)
    assert pool.free_count("load") == 8
    assert not worker._deferred


class FakePinnedCodec(FakeInPlaceCodec):
    supports_pinned_id_upload = True

    def __init__(self) -> None:
        super().__init__()
        self.pinned: list = []

    def prepare_block_id_groups(self, groups, *, device, stream, pinned_upload=False):
        self.pinned.append(pinned_upload)
        return super().prepare_block_id_groups(groups, device=device, stream=stream)


def test_deferred_unpack_uploads_block_ids_from_pinned_memory(
    cluster, make_in_place_worker, deferred_events
):
    codec = FakePinnedCodec()
    worker, _gpu, codec, stream = make_in_place_worker(codec=codec)
    worker._do_save_req(_save_req(5, 40))
    codec.pinned.clear()
    worker._do_load_req(_load_req(5, hbm=8, lmc=40, block_ids=list(range(100, 110))))
    assert codec.pinned == [False, False]  # the fenced path is unchanged
    _defer(worker, stream)
    worker._do_save_req(_save_req(6, 40))
    codec.pinned.clear()
    worker._do_load_req(_load_req(6, hbm=8, lmc=40, block_ids=list(range(300, 310))))
    assert codec.pinned == [True, True]


def test_a_deferred_unpack_that_raises_holds_nothing(
    cluster, make_in_place_worker, deferred_events, monkeypatch
):
    worker, _gpu, codec, stream = make_in_place_worker(save_slots=8, load_slots=8)
    worker._do_save_req(_save_req(8, 40))
    _defer(worker, stream)
    fences = []
    monkeypatch.setattr(store_worker_mod, "_synchronize", fences.append)

    def boom(*_, **__):
        raise RuntimeError("launch failed")

    monkeypatch.setattr(codec, "chunk_major_device_buffer_to_gpu_prepared", boom)
    with pytest.raises(RuntimeError, match="launch failed"):
        worker._do_load_req(
            _load_req(8, hbm=8, lmc=40, block_ids=list(range(100, 110)))
        )
    assert not worker._deferred
    assert fences  # the slots went back only after a device fence
    assert worker._pool.free_count("load") == 8


def test_the_fenced_unpack_counts_its_wait_with_offload_profile(
    cluster, make_in_place_worker, monkeypatch
):
    worker, _gpu, _codec, _stream = make_in_place_worker(save_slots=8, load_slots=8)
    monkeypatch.setattr(worker, "_profile_enabled", lambda: True)
    worker._do_save_req(_save_req(9, 40))
    worker._do_load_req(_load_req(9, hbm=8, lmc=40, block_ids=list(range(100, 110))))
    stats = worker._unpack_stats
    assert stats.windows == 2 and stats.chunks == 4
    assert stats.bytes == 4 * PAGE_CHUNK_BYTES
    assert stats.gpu_n == 0  # synthetic streams are never timed


def test_flag_off_fenced_unpack_keeps_no_stats_and_records_no_event(
    cluster, make_in_place_worker, monkeypatch
):
    """Without OFFLOAD_PROFILE and the deferred unpack, the fenced unpack is
    the one before [UNPACK-PROF]: no timing event, no extra synchronize."""
    worker, _gpu, _codec, stream = make_in_place_worker(save_slots=8, load_slots=8)
    worker._defer_unpack = False  # whatever the environment says
    monkeypatch.setattr(worker, "_profile_enabled", lambda: False)
    # Every window would be sampled if the stats were kept.
    monkeypatch.setattr(store_worker_mod, "_UNPACK_GPU_TIMING_EVERY", 1)
    monkeypatch.setattr(store_worker_mod, "_timeable", lambda stream: True)
    events = []
    monkeypatch.setattr(
        torch.cuda, "Event", lambda **kw: events.append(kw) or pytest.fail("event")
    )
    worker._do_save_req(_save_req(10, 40))
    synced = stream.synchronized
    worker._do_load_req(_load_req(10, hbm=8, lmc=40, block_ids=list(range(100, 110))))
    assert worker.get_finished().failed_loading == set()
    assert events == []
    assert worker._unpack_stats.windows == 0
    assert stream.synchronized == synced + 2  # one fence per window, as before


def test_store_copy_knobs_default_off(monkeypatch):
    from atom.utils import envs

    for name in (
        "ATOM_STORE_DEFER_UNPACK",
        "ATOM_STORE_DEFER_UNPACK_MAX_FRAC",
        "ATOM_STORE_UNPACK_GPU_TIMING_EVERY",
        "ATOM_STORE_SIDE_STREAM_COPY",
    ):
        monkeypatch.delenv(name, raising=False)
    assert envs.ATOM_STORE_DEFER_UNPACK is False
    assert envs.ATOM_STORE_SIDE_STREAM_COPY is False
    assert envs.ATOM_STORE_DEFER_UNPACK_MAX_FRAC == 0.75
    assert envs.ATOM_STORE_UNPACK_GPU_TIMING_EVERY == 8
    monkeypatch.setenv("ATOM_STORE_DEFER_UNPACK_MAX_FRAC", "")
    assert envs.ATOM_STORE_DEFER_UNPACK_MAX_FRAC == 0.75
    monkeypatch.setenv("ATOM_STORE_DEFER_UNPACK_MAX_FRAC", "3")
    assert envs.ATOM_STORE_DEFER_UNPACK_MAX_FRAC == 1.0
    monkeypatch.setenv("ATOM_STORE_DEFER_UNPACK_MAX_FRAC", "-1")
    with pytest.raises(ValueError, match="ATOM_STORE_DEFER_UNPACK_MAX_FRAC"):
        _ = envs.ATOM_STORE_DEFER_UNPACK_MAX_FRAC


def test_defer_unpack_flag_is_read_per_worker(cluster, monkeypatch):
    monkeypatch.setenv("ATOM_STORE_DEFER_UNPACK", "1")
    worker = MooncakeStoreOffloadConnector(_config())
    try:
        assert worker._defer_unpack is True
    finally:
        worker.close()


@pytest.mark.parametrize("side", [False, True])
def test_side_stream_copy_switch(cluster, monkeypatch, side):
    if side:
        monkeypatch.setenv("ATOM_STORE_SIDE_STREAM_COPY", "1")
    else:
        monkeypatch.delenv("ATOM_STORE_SIDE_STREAM_COPY", raising=False)
    worker = MooncakeStoreOffloadConnector(_config())
    try:
        stream = FakeStream()
        worker.set_forward_stream(stream)
        # Off: the copies stage on the forward's stream, as before.
        assert worker.STAGES_ON_FORWARD_STREAM is (not side)
        assert worker._forward_stream is (None if side else stream)
        # The class default is untouched either way.
        assert MooncakeStoreOffloadConnector.STAGES_ON_FORWARD_STREAM is True
    finally:
        worker.close()


# --- explicit requester GET destination readiness -------------------------


def _enable_native_destination_ready(monkeypatch):
    original = FakeStore.batch_get_into
    monkeypatch.setattr(
        FakeStore,
        "supports_get_destination_ready",
        lambda self: True,
        raising=False,
    )

    def get(store, keys, ptrs, sizes, *, destination_ready=False):
        store.calls.append(("destination_ready", destination_ready))
        return original(store, keys, ptrs, sizes)

    monkeypatch.setattr(FakeStore, "batch_get_into", get)


def test_destination_ready_defaults_off_and_probe_stays_ordered(
    cluster, one_rank, monkeypatch
):
    monkeypatch.delenv("ATOM_MOONCAKE_GET_DESTINATION_READY", raising=False)
    _enable_native_destination_ready(monkeypatch)
    worker = MooncakeStoreOffloadConnector(_registering_config())
    try:
        worker.register_kv_caches(_kv_caches(), num_blocks=8)
        [store] = cluster.stores
        assert worker._destination_ready_pool is None
        assert ("destination_ready", False) in store.calls
        slots = worker._pool.acquire("load", 1)
        worker._get_chunks(worker._client, ["missing"], slots)
        assert store.calls[-2] == ("destination_ready", False)
        worker._pool.release(slots)
    finally:
        worker.close()


def test_destination_ready_requires_successful_probe_and_leased_load_slots(
    cluster, one_rank, monkeypatch
):
    monkeypatch.setenv("ATOM_MOONCAKE_GET_DESTINATION_READY", "1")
    _enable_native_destination_ready(monkeypatch)
    syncs = []
    monkeypatch.setattr(worker_mod, "_synchronize", lambda d: syncs.append(d))
    worker = MooncakeStoreOffloadConnector(_registering_config())
    try:
        worker.register_kv_caches(_kv_caches(), num_blocks=8)
        [store] = cluster.stores
        pool = worker._pool
        assert len(syncs) >= 2
        assert worker._destination_ready_pool is pool
        assert [c for c in store.calls if c[0] == "destination_ready"] == [
            ("destination_ready", False)
        ]
        for region, expected in (("save", False), ("load", True)):
            slots = pool.acquire(region, 1)
            worker._get_chunks(worker._client, ["missing"], slots)
            assert store.calls[-2] == ("destination_ready", expected)
            pool.release(slots)
        # A generic client call keeps the old three-argument native API.
        worker._client.get([], [], [])
        assert store.calls[-2] == ("destination_ready", False)
    finally:
        worker.close()


def test_destination_ready_old_native_fails_before_probe(
    cluster, one_rank, monkeypatch
):
    monkeypatch.setenv("ATOM_MOONCAKE_GET_DESTINATION_READY", "1")
    worker = MooncakeStoreOffloadConnector(_registering_config())
    try:
        with pytest.raises(RuntimeError, match="supporting destination_ready"):
            worker.register_kv_caches(_kv_caches(), num_blocks=8)
        [store] = cluster.stores
        assert store.closed
        assert not any(c[0] in ("register", "get", "put") for c in store.calls)
        assert worker._destination_ready_pool is None
    finally:
        worker.close()


def test_destination_ready_failed_probe_never_enables(cluster, one_rank, monkeypatch):
    monkeypatch.setenv("ATOM_MOONCAKE_GET_DESTINATION_READY", "1")
    _enable_native_destination_ready(monkeypatch)
    cluster.silent_gets = True
    worker = MooncakeStoreOffloadConnector(_registering_config())
    try:
        with pytest.raises(RuntimeError, match="differs from the one written"):
            worker.register_kv_caches(_kv_caches(), num_blocks=8)
        assert worker._destination_ready_pool is None
        assert worker._pool is None
        assert not any(
            c == ("destination_ready", True) for c in cluster.stores[0].calls
        )
    finally:
        worker.close()


def test_destination_ready_native_typeerror_is_not_retried(
    cluster, make_worker, monkeypatch
):
    _enable_native_destination_ready(monkeypatch)
    worker, _ = make_worker()
    pool = worker._pool
    worker._get_destination_ready_requested = True
    worker._destination_ready_pool = pool
    calls = []

    def fail_after_submission(*args, **kwargs):
        calls.append(kwargs)
        raise TypeError("a failure after native submission")

    monkeypatch.setattr(worker._client._store, "batch_get_into", fail_after_submission)
    slots = pool.acquire("load", 1)
    with pytest.raises(TypeError, match="after native submission"):
        worker._get_chunks(worker._client, ["key"], slots)
    assert calls == [{"destination_ready": True}]
    # The surrounding load loop quarantines such exceptions. This direct
    # private-call test retains ownership and applies the same settlement.
    pool.quarantine(slots)
    assert pool.quarantined("load") == 1


def test_destination_ready_direct_client_refusal_submits_nothing(cluster):
    client = store_client.MooncakeStoreClient(
        local_hostname="10.0.0.2",
        metadata_server=METADATA,
        master_server_addr=MASTER,
        protocol="tcp",
        rdma_devices="",
    )
    try:
        with pytest.raises(store_client.CallRefused, match="destination_ready"):
            client.get(["key"], [1], [4], destination_ready=True)
        assert not any(c[0] == "get" for c in cluster.stores[0].calls)
    finally:
        client.close()


def _destination_ready_builder(build, monkeypatch):
    _enable_native_destination_ready(monkeypatch)

    def ready_build(**kwargs):
        result = build(**kwargs)
        worker = result[0]
        worker._get_destination_ready_requested = True
        worker._probe_store(
            worker._client, worker._pool, worker._namespace, worker._rank
        )
        assert worker._destination_ready_pool is worker._pool
        return result

    return ready_build


@pytest.mark.parametrize("mode", [1, 2])
def test_destination_ready_pipeline_keeps_unpack_event_ownership(
    cluster, make_in_place_worker, monkeypatch, mode
):
    test_pipelined_load_queues_unpacks_and_settles_their_slots(
        cluster,
        _destination_ready_builder(make_in_place_worker, monkeypatch),
        monkeypatch,
        mode,
    )
    assert any(c == ("destination_ready", True) for c in cluster.stores[0].calls)


def test_destination_ready_deferred_holds_slots_until_last_event(
    cluster, make_in_place_worker, deferred_events, monkeypatch
):
    test_deferred_unpack_reports_without_a_fence_and_holds_its_slots(
        cluster,
        _destination_ready_builder(make_in_place_worker, monkeypatch),
        deferred_events,
    )
    assert any(c == ("destination_ready", True) for c in cluster.stores[0].calls)


def test_destination_ready_raised_get_quarantines_whole_window(
    cluster, make_worker, monkeypatch
):
    test_a_get_that_raises_quarantines_its_window(
        cluster, _destination_ready_builder(make_worker, monkeypatch)
    )
    assert any(c == ("destination_ready", True) for c in cluster.stores[0].calls)


def test_destination_ready_unpack_failure_waits_before_slot_release(
    cluster, make_worker, monkeypatch
):
    test_load_gpu_failure_reports_one_failure(
        cluster, _destination_ready_builder(make_worker, monkeypatch)
    )
    assert any(c == ("destination_ready", True) for c in cluster.stores[0].calls)


def test_destination_ready_capability_failure_closes_client_without_transfer(
    cluster, one_rank, monkeypatch
):
    monkeypatch.setenv("ATOM_MOONCAKE_GET_DESTINATION_READY", "1")

    def fail(store):
        raise RuntimeError("capability query failed")

    monkeypatch.setattr(
        FakeStore, "supports_get_destination_ready", fail, raising=False
    )
    worker = MooncakeStoreOffloadConnector(_registering_config())
    try:
        with pytest.raises(RuntimeError, match="capability query failed"):
            worker.register_kv_caches(_kv_caches(), num_blocks=8)
        [store] = cluster.stores
        assert store.closed
        assert not any(c[0] in ("get", "put", "register") for c in store.calls)
    finally:
        worker.close()
