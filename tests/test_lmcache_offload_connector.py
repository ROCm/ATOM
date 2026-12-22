# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2025 ATOM Project Contributors

from __future__ import annotations

import logging
import sys
import threading
import types
from collections import OrderedDict
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

_torch_stub = None
try:
    import torch
except ModuleNotFoundError:
    # Import-time only. The atom modules imported below do `import torch` at
    # their own module scope, so `torch` has to be resolvable while this file is
    # collected; a bare stub satisfies that. The torch-*using* tests here still
    # need real torch (CI runs on CPU torch) and error without it -- the stub
    # only keeps collection from aborting. Keep a handle so it can be removed the
    # moment those imports have bound their references (see below): left in
    # place, this empty module becomes *the* `torch` for every module collected
    # afterwards, and since `run_unit_tests.sh` collects all of `tests/` in each
    # of its processes with unpinned order, a later module's `import torch` then finds a
    # namespace with no `uint8`/`Tensor`/`cuda` and fails at collection -- which
    # aborts the whole ~4100-test run rather than one file. This is the manual
    # equivalent of the `monkeypatch.setitem` restore every other stub in this
    # file uses; `monkeypatch` is unavailable at import scope.
    _torch_stub = types.ModuleType("torch")
    sys.modules["torch"] = _torch_stub

from aiter_stub import stubbed_aiter
from conftest import MockConfig, with_min_load

from atom.config import KVCacheTensor
from atom.kv_transfer.disaggregation import (
    ConnectorCompletion,
    KVConnectorOutput,
    KVOutputAggregator,
)
from atom.kv_transfer.disaggregation.types import (
    KVTransferRegion,
    LoadOperationId,
    SaveOperationId,
    StateStoreOperationId,
    StateTouchId,
    connector_metadata_has_work,
)
from atom.kv_transfer.offload import _block_gpu_connector
from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload._block_gpu_connector import BlockGPUConnector
from atom.kv_transfer.offload._offload_common import (
    OffloadSchedulerMixin,
    SaveLifecycle,
    wait_save_fence,
)
from atom.kv_transfer.offload.dense.connector import (
    DenseOffloadConnector,
    DenseOffloadScheduler,
)
from atom.kv_transfer.offload.dense.kv_byte_codec import (
    DenseKVByteCodec,
)
from atom.kv_transfer.offload.hybrid.dsv4 import policy as connector_module
from atom.kv_transfer.offload.hybrid.dsv4.codec import DSV4PageSlotCodec
from atom.kv_transfer.offload.hybrid.dsv4.connector import (
    DSV4_CHECKPOINT_SAVE_CHANNEL,
    DSV4_PAGE_SAVE_CHANNEL,
)
from atom.kv_transfer.offload.hybrid.dsv4.connector import (
    DSV4OffloadConnector as LMCacheOffloadConnector,
)
from atom.kv_transfer.offload.hybrid.dsv4.connector import (
    DSV4OffloadScheduler as LMCacheOffloadConnectorScheduler,
)
from atom.kv_transfer.offload.hybrid.dsv4.policy import (
    _chained_prefix_hashes,
)
from atom.kv_transfer.offload.hybrid.kimi_k3.connector import (
    STATE_INDEX_CHANNEL,
    STATE_TOUCH_CHANNEL,
    STATE_TOUCH_REFRESH_CHANNEL,
    KimiK3OffloadConnector,
    KimiK3OffloadScheduler,
    save_stall_seconds,
)
from atom.kv_transfer.offload.hybrid.kimi_k3.state_object import (
    StateByteCodec,
    TouchResult,
)
from atom.kv_transfer.offload.hybrid.kimi_k3.state_tier import (
    StateOffloadTier,
    _JointPark,
)
from atom.kv_transfer.offload.hybrid.qwen.connector import (
    QwenOffloadConnector,
    QwenOffloadScheduler,
)
from atom.kv_transfer.offload.metadata import (
    ATOMRawBytesLMCacheMetadata,
    LMCacheOffloadMetadata,
    LMCacheReqMeta,
    SaveSpec,
    SlotLoadSpec,
    SlotSaveSpec,
)
from atom.model_engine.block_manager import BlockManager
from atom.model_engine.early_load import EarlyLoadState
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import OffloadJointRecord, SequenceStatus
from atom.sampling_params import SamplingParams

with stubbed_aiter():
    # `engine_core` imports `async_proc`, which binds AITER names at import.
    from atom.model_engine.engine_core import EngineCore
    from atom.model_engine.pp_engine_core import PPEngineCoreProc

if _torch_stub is not None and sys.modules.get("torch") is _torch_stub:
    # The torch-dependent atom imports above have bound their `torch` references,
    # so the import-time stub has done its job. Restore the prior absent state --
    # only if our exact stub is still installed -- so a later-collected module
    # re-resolves `torch` itself (real on CI, its own guard otherwise) rather
    # than inheriting an empty namespace from this file. See the install site.
    del sys.modules["torch"]


class _LookupClient:
    def __init__(self, hit: int) -> None:
        self.hit = hit
        self.cleared = []

    def lookup(self, token_ids, lookup_id):
        return self.hit

    def clear_lookup_status(self, lookup_id):
        self.cleared.append(lookup_id)


class _FailingLookupClient(_LookupClient):
    def lookup(self, token_ids, lookup_id):
        raise RuntimeError("lookup failed")


class _OffloadMixinStub(OffloadSchedulerMixin):
    """Concrete `OffloadSchedulerMixin` for tests that exercise only frontier and
    completion mechanics, not a real save/load lifecycle.

    The mixin now declares the seven save/load methods abstract (a missing
    forwarder is a construction-time TypeError, not a silent no-op behind the
    shell). Test doubles must therefore satisfy the contract; this base fills it
    with harmless defaults so the ABC constructs, and each local `_Connector`
    overrides the one or two methods it asserts on.
    """

    is_producer = False
    is_offload = True

    def save_finished(self, req_id) -> None: ...
    def abandon_save(self, req_id) -> None: ...
    def release_stalled_save(self, seq) -> None: ...
    def source_blocks_released(self, seq) -> None: ...
    def load_failed(self, req_id) -> bool:
        return False

    def load_finished(self, req_id) -> bool:
        return True

    def cancel_pending_load(self, seq) -> None: ...


def _scheduler() -> LMCacheOffloadConnectorScheduler:
    sched = LMCacheOffloadConnectorScheduler.__new__(LMCacheOffloadConnectorScheduler)
    sched._config = SimpleNamespace()
    sched.kv_role = "offload"
    sched._do_save = True
    sched._do_load = True
    sched.block_size = 4
    sched.chunk_size = 4
    sched._lookup_client = _LookupClient(hit=0)
    sched._load_specs = {}
    sched._reqs_need_recv = {}
    sched._load_save_floors = {}
    sched._hit_save_floors = {}
    sched._save_tracker = {}
    sched._save_nonce = 0
    sched._load_nonce = 0
    sched._load_lifecycles = {}
    sched._active_load_operations = {}
    sched._save_inflight = {}
    sched._save_watermark_rollback = {}
    sched._finished_save_progress_at = {}
    sched._lookup_in_step = []
    sched._handoff_loads = set()
    sched.hash_block_size = 4
    sched.resume_alignment = 4
    sched.sidecar_interval = 0
    sched._committed_sidecar_hashes = set()
    sched._sidecar_save_inflight = {}
    sched._failed_sidecar_saves = {}
    sched._pending_slot_loads = {}
    sched._active_slot_loads = {}
    sched._sidecar_hash_cache = {}
    sched._load_inflight_tokens = {}
    sched._save_inflight_tokens = {}
    sched._load_failed_seqs = {}
    sched.total_suppressed_load_retries = 0
    sched.total_lookups_skipped_by_memo = 0
    sched.total_load_requests = 0
    sched.total_loaded_tokens = 0
    sched.total_load_failures = 0
    sched.total_save_requests = 0
    sched.total_saved_tokens = 0
    sched._min_load_tokens = 0
    sched._lock = threading.Lock()
    sched._done_load = set()
    return sched


def _stateful_scheduler(hit: int) -> LMCacheOffloadConnectorScheduler:
    sched = _scheduler()
    sched.block_size = 256
    sched.hash_block_size = 256
    sched.chunk_size = 8192
    sched.resume_alignment = 8192
    sched.sidecar_interval = 8192
    sched._lookup_client = _LookupClient(hit=hit)
    return sched


def _stateful_seq(
    *,
    req_id: int,
    num_prompt_tokens: int,
    num_cached_tokens: int = 0,
    group: int = -1,
) -> SimpleNamespace:
    return SimpleNamespace(
        id=req_id,
        num_prompt_tokens=num_prompt_tokens,
        token_ids=list(range(num_prompt_tokens)),
        num_cached_tokens=num_cached_tokens,
        block_table=list(range((num_prompt_tokens + 255) // 256)),
        has_per_req_cache=True,
        cache_seed=-1,
        state_slot=group,
        prefix_hashes_published=True,
        _state_initialized_after_alloc=True,
        offload_joint=OffloadJointRecord(),
    )


def _commit_sidecar(
    sched: LMCacheOffloadConnectorScheduler,
    seq: SimpleNamespace,
    boundary: int,
) -> int:
    boundary_hash = _chained_prefix_hashes(seq.token_ids, sched.hash_block_size, -1)[
        boundary
    ]
    sched._committed_sidecar_hashes.add(boundary_hash)
    return boundary_hash


def test_bounded_commit_index_evicts_oldest_and_supports_set_operations():
    index = connector_module._BoundedLRUSet(2)

    index.add(1)
    index.add(2)
    index.add(3)

    assert set(index) == {2, 3}
    assert 1 not in index
    index.discard(2)
    assert set(index) == {3}
    index.clear()
    assert len(index) == 0


def test_bounded_commit_index_touching_duplicate_refreshes_recency():
    index = connector_module._BoundedLRUSet(2)
    index.add(1)
    index.add(2)

    index.add(1)
    index.add(3)

    assert set(index) == {1, 3}
    assert len(index) == 2


@pytest.mark.parametrize(
    "value",
    [True, False, 0, -1, 1.5, "1.5", "not-an-int"],
)
def test_committed_sidecar_capacity_rejects_invalid_values(
    monkeypatch,
    value,
):
    monkeypatch.delenv("OFFLOAD_COMMITTED_SIDECAR_CAPACITY", raising=False)
    kvc = {
        "kv_connector_extra_config": {
            "committed_sidecar_index_capacity": value,
        }
    }

    with pytest.raises(ValueError, match="committed sidecar index capacity"):
        connector_module._committed_sidecar_capacity(kvc)


def test_committed_sidecar_capacity_precedence(monkeypatch):
    monkeypatch.setenv("OFFLOAD_COMMITTED_SIDECAR_CAPACITY", "7")

    assert connector_module._committed_sidecar_capacity({}) == 7
    assert (
        connector_module._committed_sidecar_capacity(
            {
                "kv_connector_extra_config": {
                    "committed_sidecar_index_capacity": 3,
                }
            }
        )
        == 3
    )

    monkeypatch.delenv("OFFLOAD_COMMITTED_SIDECAR_CAPACITY")
    assert connector_module._committed_sidecar_capacity({}) == 65536


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "not-an-int"])
def test_committed_sidecar_capacity_rejects_invalid_env(monkeypatch, value):
    monkeypatch.setenv("OFFLOAD_COMMITTED_SIDECAR_CAPACITY", value)

    with pytest.raises(
        ValueError,
        match="committed sidecar index capacity|OFFLOAD_COMMITTED_SIDECAR_CAPACITY",
    ):
        connector_module._committed_sidecar_capacity({})


def _install_fake_fused_chunk_major(codec: DenseKVByteCodec) -> None:
    def _pack(
        segments,
        seg_block_bytes,
        chunk_block_counts,
        flat_block_ids,
        device_buf,
    ) -> None:
        offset = 0
        cursor = 0
        for count in chunk_block_counts:
            block_ids = flat_block_ids[cursor : cursor + count]
            cursor += count
            idx = torch.tensor(block_ids, dtype=torch.long, device=codec.device)
            for seg, nbytes in zip(segments, seg_block_bytes):
                src = seg.index_select(0, idx).contiguous().view(torch.uint8)
                device_buf[offset : offset + count * nbytes].copy_(src.reshape(-1))
                offset += count * nbytes

    def _unpack(
        device_buf,
        segments,
        seg_block_bytes,
        chunk_block_counts,
        flat_block_ids,
    ) -> None:
        offset = 0
        cursor = 0
        for count in chunk_block_counts:
            block_ids = flat_block_ids[cursor : cursor + count]
            cursor += count
            idx = torch.tensor(block_ids, dtype=torch.long, device=codec.device)
            for seg, nbytes in zip(segments, seg_block_bytes):
                src = device_buf[offset : offset + count * nbytes]
                src = src.view(seg.dtype).reshape((count,) + tuple(seg.shape[1:]))
                seg.index_copy_(0, idx, src)
                offset += count * nbytes

    prepared_groups = []
    prepared_pack_indices = []
    prepared_unpack_indices = []

    def _prepare(segments, seg_block_bytes, groups, device):
        normalized = tuple(
            (tuple(chunk_block_counts), tuple(flat_block_ids))
            for chunk_block_counts, flat_block_ids in groups
        )
        prepared_groups.append(normalized)
        return SimpleNamespace(
            segments=segments,
            seg_block_bytes=seg_block_bytes,
            groups=normalized,
            device=device,
            group_count=len(normalized),
            upload_count=int(any(ids for _counts, ids in normalized)),
        )

    def _pack_prepared(prepared, group_index, device_buf):
        prepared_pack_indices.append(group_index)
        counts, ids = prepared.groups[group_index]
        _pack(
            prepared.segments,
            prepared.seg_block_bytes,
            counts,
            ids,
            device_buf,
        )

    def _unpack_prepared(prepared, group_index, device_buf):
        prepared_unpack_indices.append(group_index)
        counts, ids = prepared.groups[group_index]
        _unpack(
            device_buf,
            prepared.segments,
            prepared.seg_block_bytes,
            counts,
            ids,
        )

    codec._fused_kv_staging = SimpleNamespace(
        fused_pack_chunk_major=_pack,
        fused_unpack_chunk_major=_unpack,
        prepare_chunk_major_groups=_prepare,
        fused_pack_chunk_major_prepared=_pack_prepared,
        fused_unpack_chunk_major_prepared=_unpack_prepared,
        prepared_groups=prepared_groups,
        prepared_pack_indices=prepared_pack_indices,
        prepared_unpack_indices=prepared_unpack_indices,
    )


def _registration_connector() -> LMCacheOffloadConnector:
    connector = LMCacheOffloadConnector.__new__(LMCacheOffloadConnector)
    connector._config = with_min_load(
        SimpleNamespace(
            kv_transfer_config={},
            kv_cache_block_size=4,
        )
    )
    connector.block_size = 4
    connector.chunk_size = None
    connector._do_save = True
    connector._do_load = True
    connector._engine = None
    connector._codec = None
    connector._lookup_server = None
    return connector


def _dense_registration_connector() -> DenseOffloadConnector:
    connector = DenseOffloadConnector.__new__(DenseOffloadConnector)
    connector._config = with_min_load(
        SimpleNamespace(
            kv_transfer_config={},
            kv_cache_block_size=4,
            decode_context_parallel_size=1,
        )
    )
    connector.block_size = 4
    connector.virtual_block_size = 4
    connector.chunk_size = None
    connector._do_save = True
    connector._do_load = True
    connector._engine = None
    connector._codec = None
    connector._lookup_server = None
    # `register_kv_caches` logs the pool widths, which a real worker sets in
    # `__init__`; this connector is built through `__new__`.
    connector.save_workers = 1
    connector.load_workers = 1
    return connector


def _install_registration_dependencies(monkeypatch) -> dict:
    captured = {}

    parallel_state_module = types.ModuleType("aiter.dist.parallel_state")
    parallel_state_module.get_tp_group = lambda: SimpleNamespace(
        rank_in_group=0,
        world_size=1,
    )
    aiter_dist_module = types.ModuleType("aiter.dist")
    aiter_dist_module.__path__ = []
    aiter_dist_module.parallel_state = parallel_state_module
    aiter_module = types.ModuleType("aiter")
    aiter_module.__path__ = []
    aiter_module.dist = aiter_dist_module

    class _FakeEngine:
        def __init__(self, gpu_connector) -> None:
            self.gpu_connector = gpu_connector
            self.storage_manager = SimpleNamespace(list_backends=dict)
            self.post_initialized = False

        def post_init(self) -> None:
            self.post_initialized = True

    class _FakeEngineBuilder:
        @staticmethod
        def get_or_create(
            instance_id,
            cfg,
            metadata,
            gpu_connector,
            process_tokens,
            create_gpu_connector,
        ):
            captured.update(
                instance_id=instance_id,
                cfg=cfg,
                metadata=metadata,
                gpu_connector=gpu_connector,
                process_tokens=process_tokens,
                create_gpu_connector=create_gpu_connector,
            )
            engine = _FakeEngine(gpu_connector)
            captured["engine"] = engine
            return engine

    cache_engine_module = types.ModuleType("lmcache.v1.cache_engine")
    cache_engine_module.LMCacheEngineBuilder = _FakeEngineBuilder
    memory_management_module = types.ModuleType("lmcache.v1.memory_management")
    memory_management_module.MemoryFormat = SimpleNamespace(KV_2LTD=object())

    class _FakeLookupClientFactory:
        @staticmethod
        def create_lookup_server(engine, metadata):
            captured["lookup_server_args"] = (engine, metadata)
            return SimpleNamespace()

    lookup_factory_module = types.ModuleType("lmcache.v1.lookup_client.factory")
    lookup_factory_module.LookupClientFactory = _FakeLookupClientFactory
    lookup_client_module = types.ModuleType("lmcache.v1.lookup_client")
    lookup_client_module.__path__ = []
    lookup_client_module.factory = lookup_factory_module
    lmcache_v1_module = types.ModuleType("lmcache.v1")
    lmcache_v1_module.__path__ = []
    lmcache_v1_module.cache_engine = cache_engine_module
    lmcache_v1_module.memory_management = memory_management_module
    lmcache_v1_module.lookup_client = lookup_client_module
    lmcache_module = types.ModuleType("lmcache")
    lmcache_module.__path__ = []
    lmcache_module.v1 = lmcache_v1_module

    for name, module in (
        ("aiter", aiter_module),
        ("aiter.dist", aiter_dist_module),
        ("aiter.dist.parallel_state", parallel_state_module),
        ("lmcache", lmcache_module),
        ("lmcache.v1", lmcache_v1_module),
        ("lmcache.v1.cache_engine", cache_engine_module),
        ("lmcache.v1.memory_management", memory_management_module),
        ("lmcache.v1.lookup_client", lookup_client_module),
        ("lmcache.v1.lookup_client.factory", lookup_factory_module),
    ):
        monkeypatch.setitem(sys.modules, name, module)

    cfg = SimpleNamespace(
        chunk_size=8,
        local_cpu=True,
        max_local_cpu_size=1,
        local_disk=None,
        max_local_disk_size=0,
        store_location=None,
        retrieve_locations=None,
    )
    base_metadata = SimpleNamespace(chunk_size=cfg.chunk_size)
    base_metadata.is_first_rank = lambda: True
    monkeypatch.setattr(offcfg, "build_lmcache_config", lambda _config: cfg)
    monkeypatch.setattr(
        offcfg,
        "build_lmcache_metadata",
        lambda _config, _cfg, _world, _rank: base_metadata,
    )
    # Registration tests run without importing a real Triton runtime. Individual
    # startup-failure coverage overrides this property below.
    monkeypatch.setattr(
        DSV4PageSlotCodec,
        "has_fused_chunk_major_staging",
        property(lambda _codec: True),
    )
    return captured


def _page_transfer_tensors(
    *unit_bytes: int,
    num_blocks: int,
) -> SimpleNamespace:
    regions = [
        KVTransferRegion(
            base_addr=0x1000 + index * 0x1000,
            total_bytes=num_blocks * nbytes,
            unit_bytes=nbytes,
        )
        for index, nbytes in enumerate(unit_bytes)
    ]
    return SimpleNamespace(block_regions=regions, num_blocks=num_blocks)


def test_register_empty_kv_caches_with_page_regions_selects_page_codec(monkeypatch):
    import torch

    if not hasattr(torch, "device"):
        pytest.skip("real torch is unavailable")

    captured = _install_registration_dependencies(monkeypatch)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 7)
    connector = _registration_connector()
    transfer_tensors = _page_transfer_tensors(24, 40, num_blocks=3)

    connector.register_kv_caches({}, transfer_tensors, num_blocks=3)

    assert isinstance(connector._codec, DSV4PageSlotCodec)
    assert connector._codec.num_blocks == 3
    assert connector._codec.device == torch.device("cuda:7")
    assert captured["gpu_connector"].codec is connector._codec


def test_register_page_regions_fails_before_engine_when_triton_is_unavailable(
    monkeypatch,
):
    captured = _install_registration_dependencies(monkeypatch)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        DSV4PageSlotCodec,
        "has_fused_chunk_major_staging",
        property(lambda _codec: False),
    )
    connector = _registration_connector()

    with pytest.raises(RuntimeError, match="requires Triton fused staging"):
        connector.register_kv_caches(
            {},
            _page_transfer_tensors(32, num_blocks=2),
            num_blocks=2,
        )

    assert "engine" not in captured


def test_dense_backend_registers_dense_kv_byte_codec(monkeypatch):
    import torch

    if not hasattr(torch, "zeros"):
        pytest.skip("real torch is unavailable")

    _install_registration_dependencies(monkeypatch)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    connector = _dense_registration_connector()
    kv_caches = {
        "l0": KVCacheTensor(
            layer_num=0,
            k_cache=torch.zeros((3, 8), dtype=torch.uint8),
            v_cache=None,
            k_scale=None,
            v_scale=None,
        )
    }

    connector.register_kv_caches(
        kv_caches,
        _page_transfer_tensors(8, num_blocks=3),
        num_blocks=3,
    )

    assert type(connector._codec) is DenseKVByteCodec
    assert connector._codec.bytes_per_block == 8


def test_register_page_regions_rejects_invalid_region_geometry(monkeypatch):
    import torch

    if not hasattr(torch, "device"):
        pytest.skip("real torch is unavailable")

    _install_registration_dependencies(monkeypatch)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    connector = _registration_connector()
    transfer_tensors = SimpleNamespace(
        block_regions=[
            KVTransferRegion(
                base_addr=0x1000,
                total_bytes=63,
                unit_bytes=32,
            )
        ],
        num_blocks=2,
    )

    with pytest.raises(
        ValueError,
        match=r"PAGE region 0 total_bytes is too small; got 63, need 64",
    ):
        connector.register_kv_caches({}, transfer_tensors, num_blocks=2)


def test_register_stateful_page_requires_full_slot_regions_before_engine_start(
    monkeypatch,
):
    import torch

    if not hasattr(torch, "device"):
        pytest.skip("real torch is unavailable")

    captured = _install_registration_dependencies(monkeypatch)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    connector = _registration_connector()
    transfer_tensors = _page_transfer_tensors(32, num_blocks=2)
    transfer_tensors.num_slots = 4
    transfer_tensors.swa_block_regions = []
    transfer_tensors.slot_regions = []

    with pytest.raises(
        ValueError,
        match="full per-request SLOT regions",
    ):
        connector.register_kv_caches({}, transfer_tensors, num_blocks=2)

    assert "instance_id" not in captured
    assert "engine" not in captured
    assert connector._engine is None


@pytest.mark.parametrize(
    ("regions", "expected_count", "message"),
    [
        pytest.param(
            [KVTransferRegion(0x1000, 128, 32, reverse_indexed=True)],
            2,
            "expected 2 full per-request SLOT regions, got 1",
            id="missing-fp8-plane",
        ),
        pytest.param(
            [KVTransferRegion(0x1000, 128, 32, reverse_indexed=True)],
            None,
            "expected_full_slot_region_count",
            id="missing-expected-count",
        ),
        pytest.param(
            [KVTransferRegion(0x1000, 128, 32, reverse_indexed=True)],
            0,
            "expected_full_slot_region_count must be a positive integer",
            id="invalid-expected-count",
        ),
        pytest.param(
            [KVTransferRegion(0x1000, 128, 32, reverse_indexed=True)],
            True,
            "expected_full_slot_region_count must be a positive integer",
            id="boolean-expected-count",
        ),
        pytest.param(
            [KVTransferRegion(0x1000, 128, 32, reverse_indexed=False)],
            1,
            "reverse_indexed=True",
            id="forward-indexed",
        ),
        pytest.param(
            [KVTransferRegion(0, 128, 32, reverse_indexed=True)],
            1,
            "base_addr must be > 0",
            id="zero-base",
        ),
        pytest.param(
            [KVTransferRegion(0x1000 + 0.5, 128, 32, reverse_indexed=True)],
            1,
            "base_addr must be an integer",
            id="noninteger-base",
        ),
        pytest.param(
            [KVTransferRegion(0x1000, 128, 0, reverse_indexed=True)],
            1,
            "unit_bytes must be > 0",
            id="zero-unit",
        ),
        pytest.param(
            [KVTransferRegion(0x1000, 128, 32.5, reverse_indexed=True)],
            1,
            "unit_bytes must be an integer",
            id="noninteger-unit",
        ),
        pytest.param(
            [KVTransferRegion(0x1000, 0, 32, reverse_indexed=True)],
            1,
            "total_bytes must be > 0",
            id="zero-total",
        ),
        pytest.param(
            [KVTransferRegion(0x1000, 128.5, 32, reverse_indexed=True)],
            1,
            "total_bytes must be an integer",
            id="noninteger-total",
        ),
        pytest.param(
            [KVTransferRegion(0x1000, 127, 32, reverse_indexed=True)],
            1,
            "total_bytes is too small; got 127, need 128",
            id="insufficient-capacity",
        ),
    ],
)
def test_register_rejects_malformed_full_slot_geometry_before_engine_start(
    monkeypatch,
    regions,
    expected_count,
    message,
):
    import torch

    if not hasattr(torch, "device"):
        pytest.skip("real torch is unavailable")

    captured = _install_registration_dependencies(monkeypatch)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    connector = _registration_connector()
    transfer_tensors = _page_transfer_tensors(32, num_blocks=2)
    transfer_tensors.num_slots = 4
    for index, region in enumerate(regions):
        if region.semantic_role is None:
            region.semantic_role = f"test.slot.{index}"
    transfer_tensors.swa_block_regions = regions
    transfer_tensors.slot_regions = []
    transfer_tensors.expected_full_slot_region_count = expected_count

    with pytest.raises(ValueError, match=message):
        connector.register_kv_caches({}, transfer_tensors, num_blocks=2)

    assert "instance_id" not in captured
    assert "engine" not in captured
    assert connector._engine is None


def test_lmcache_engine_uses_selected_page_codec_bytes_per_block(monkeypatch):
    import torch

    if not hasattr(torch, "device"):
        pytest.skip("real torch is unavailable")

    captured = _install_registration_dependencies(monkeypatch)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    connector = _registration_connector()
    transfer_tensors = _page_transfer_tensors(24, 40, num_blocks=4)

    connector.register_kv_caches({}, transfer_tensors, num_blocks=4)

    assert connector._codec.bytes_per_block == 64
    assert captured["metadata"].atom_bytes_per_block == 64
    assert captured["gpu_connector"].gpu_staging_chunk_bytes == 128
    assert captured["engine"].post_initialized is True


def test_raw_bytes_metadata_shapes_are_block_rounded():
    import torch

    if not hasattr(torch, "Size"):
        pytest.skip("real torch is unavailable")

    base = SimpleNamespace(chunk_size=8)
    base.is_first_rank = lambda: True
    meta = ATOMRawBytesLMCacheMetadata(
        base,
        atom_block_size=4,
        bytes_per_block=32,
    )

    assert meta.get_dtypes() == [torch.uint8]
    assert meta.get_shapes(8) == [torch.Size((64,))]
    assert meta.get_shapes(6) == [torch.Size((64,))]
    assert meta.get_shapes(4) == [torch.Size((32,))]
    assert meta.get_shapes() == [torch.Size((64,))]


def test_raw_bytes_metadata_rejects_unaligned_chunk_size():
    import torch

    if not hasattr(torch, "Size"):
        pytest.skip("real torch is unavailable")

    base = SimpleNamespace(chunk_size=10)
    with pytest.raises(ValueError, match="chunk size must be divisible"):
        ATOMRawBytesLMCacheMetadata(
            base,
            atom_block_size=4,
            bytes_per_block=32,
        )


@pytest.mark.parametrize(
    ("cfg", "message"),
    [
        (
            SimpleNamespace(
                local_disk="/nvme/lmcache",
                max_local_disk_size=0,
                max_local_cpu_size=1,
            ),
            "LMCACHE_MAX_LOCAL_DISK_SIZE must be > 0",
        ),
        (
            SimpleNamespace(
                local_disk=None,
                max_local_disk_size=1,
                max_local_cpu_size=1,
            ),
            "LMCACHE_LOCAL_DISK is missing",
        ),
        (
            SimpleNamespace(
                local_disk="/nvme/lmcache",
                max_local_disk_size=1,
                max_local_cpu_size=0,
            ),
            "LMCACHE_MAX_LOCAL_CPU_SIZE > 0",
        ),
    ],
)
def test_lmcache_disk_config_requires_complete_host_staging(cfg, message):
    with pytest.raises(ValueError, match=message):
        offcfg.validate_lmcache_storage_config(cfg)


def test_build_lmcache_config_validates_extras_and_keeps_gds_disabled(monkeypatch):
    fake_config_module = types.ModuleType("lmcache.v1.config")

    class _FakeEngineConfig:
        @staticmethod
        def from_env():
            return SimpleNamespace(
                chunk_size=256,
                local_cpu=True,
                max_local_cpu_size=1,
                local_disk=None,
                max_local_disk_size=0,
                use_gds=True,
                lookup_server_worker_ids=None,
            )

    fake_config_module.LMCacheEngineConfig = _FakeEngineConfig
    monkeypatch.setitem(sys.modules, "lmcache", types.ModuleType("lmcache"))
    monkeypatch.setitem(sys.modules, "lmcache.v1", types.ModuleType("lmcache.v1"))
    monkeypatch.setitem(sys.modules, "lmcache.v1.config", fake_config_module)

    cfg = offcfg.build_lmcache_config(
        {
            "kv_connector_extra_config": {
                "lmcache.local_cpu": False,
                "lmcache.max_local_cpu_size": 2,
                "lmcache.local_disk": "/nvme/lmcache",
                "lmcache.max_local_disk_size": 10,
                "lmcache.use_gds": True,
            }
        }
    )

    assert cfg.local_cpu is False
    assert cfg.max_local_cpu_size == 2
    assert cfg.local_disk == "/nvme/lmcache"
    assert cfg.max_local_disk_size == 10
    assert cfg.use_gds is False
    assert cfg.lookup_server_worker_ids == []


def test_lmcache_disk_startup_fails_if_backend_was_not_created():
    conn = LMCacheOffloadConnector.__new__(LMCacheOffloadConnector)
    conn._rank = 2
    conn._engine = SimpleNamespace(
        storage_manager=SimpleNamespace(
            list_backends=lambda: {"LocalCPUBackend": "LocalCPUBackend"}
        )
    )
    cfg = SimpleNamespace(
        local_cpu=False,
        max_local_cpu_size=1,
        local_disk="/nvme/lmcache",
        max_local_disk_size=10,
        store_location=None,
        retrieve_locations=None,
    )

    with pytest.raises(RuntimeError, match="LocalDiskBackend was not created"):
        conn._validate_and_log_storage_backends(cfg)


def test_lmcache_disk_startup_logs_realized_backend_topology(caplog):
    conn = LMCacheOffloadConnector.__new__(LMCacheOffloadConnector)
    conn._rank = 0
    conn._engine = SimpleNamespace(
        storage_manager=SimpleNamespace(
            list_backends=lambda: {
                "LocalCPUBackend": "LocalCPUBackend",
                "LocalDiskBackend": "LocalDiskBackend",
            }
        )
    )
    cfg = SimpleNamespace(
        local_cpu=False,
        max_local_cpu_size=1,
        local_disk="/nvme/lmcache",
        max_local_disk_size=10,
        store_location="LocalDiskBackend",
        retrieve_locations=["LocalDiskBackend"],
    )

    with caplog.at_level(logging.INFO, logger="atom"):
        conn._validate_and_log_storage_backends(cfg)

    assert "LocalDiskBackend" in caplog.text
    assert "local_disk=/nvme/lmcache" in caplog.text


def test_lmcache_connector_maps_token_ranges_to_block_ids():
    import torch

    if not hasattr(torch, "arange"):
        pytest.skip("real torch is unavailable")

    kv_caches = {
        "l0": KVCacheTensor(
            layer_num=0,
            k_cache=torch.arange(6 * 2, dtype=torch.uint8).reshape(6, 2),
            v_cache=(torch.arange(6 * 3, dtype=torch.uint8).reshape(6, 3) + 51),
            k_scale=None,
            v_scale=None,
        )
    }
    codec = DenseKVByteCodec(kv_caches)
    connector = BlockGPUConnector(codec, block_size=4, chunk_size=8)

    assert connector._ranges_to_block_ids(
        [4],
        [12],
        block_ids=[0, 1, 2, 3, 4, 5],
    ) == [[1, 2]]
    assert connector._ranges_to_block_ids(
        [0, 8],
        [8, 16],
        block_ids=[0, 1, 2, 3, 4, 5],
    ) == [[0, 1], [2, 3]]
    with pytest.raises(ValueError, match="block-aligned"):
        connector._ranges_to_block_ids(
            [2],
            [8],
            block_ids=[0, 1, 2, 3, 4, 5],
        )


def test_dense_codec_rejects_per_request_state_by_default():
    """A GDN model registered on the plain dense path drops its slot-indexed
    recurrent state into kv_caches. The dense path cannot keep a restored KV
    prefix aligned with that state, so the codec must fail closed rather than
    skip it (which would register successfully and produce silent wrong
    output). kimi_k3 opts in via permit_per_request_state=True to skip it,
    because it owns a state tier that moves the state separately."""
    import torch

    if not hasattr(torch, "arange"):
        pytest.skip("real torch is unavailable")

    kv_caches = {
        "l0": KVCacheTensor(
            layer_num=0,
            k_cache=torch.arange(6 * 2, dtype=torch.uint8).reshape(6, 2),
            v_cache=torch.arange(6 * 2, dtype=torch.uint8).reshape(6, 2),
            k_scale=None,
            v_scale=None,
        ),
        "state": SimpleNamespace(
            per_request_state=True,
            state=torch.arange(4 * 5, dtype=torch.uint8).reshape(4, 5),
        ),
    }

    with pytest.raises(ValueError, match="per-request recurrent state"):
        DenseKVByteCodec(kv_caches)

    # Opt in (kimi_k3): the state tensor is skipped, only the KV layer is moved.
    codec = DenseKVByteCodec(kv_caches, permit_per_request_state=True)
    assert len(codec._segments) == 2  # k_cache + v_cache, state excluded
    assert codec.num_blocks == 6


# --- FP4 sparse indexer: the index region is two planes -------------------
#
# `--index_cache_dtype fp4` stores the indexer keys as packed E2M1 plus a
# separate e8m0 exponent plane (`mla_kv_pool.py` declares both). A codec that
# moves the keys without the exponents restores a prefix whose every index is
# still in bounds and whose scoring is wrong -- so these pin that both planes
# are in the moved bytes, not just that registration succeeded.

_FP4_ROWS = 64  # FP4_KV_BLOCK_SIZE
_FP4_K_TILES = 1  # index_head_dim 128 // _K_TILE 128
_FP4_NTPW = 4


def _fp4_index_kv_caches(torch, num_blocks, *, with_scale=True):
    """One DSA layer shaped like the FP4 pool's two index planes.

    Shapes follow `fp4_index_block_shapes(64, 128)`: data
    `(k_tiles, 4, rows, 16)` and scale `(k_tiles, 4, rows)`, both uint8, with
    the pool's block axis outermost.
    """
    gen = torch.arange
    kv = (gen(num_blocks * _FP4_ROWS * 16, dtype=torch.uint8) % 251).reshape(
        num_blocks, _FP4_ROWS, 16
    )
    index = (
        gen(num_blocks * _FP4_K_TILES * _FP4_NTPW * _FP4_ROWS * 16, dtype=torch.uint8)
        % 241
    ).reshape(num_blocks, _FP4_K_TILES, _FP4_NTPW, _FP4_ROWS, 16)
    scale = (
        gen(num_blocks * _FP4_K_TILES * _FP4_NTPW * _FP4_ROWS, dtype=torch.uint8) % 239
        + 3
    ).reshape(num_blocks, _FP4_K_TILES, _FP4_NTPW, _FP4_ROWS)
    return {
        "l0": KVCacheTensor(
            layer_num=0,
            k_cache=kv,
            v_cache=None,
            k_scale=None,
            v_scale=None,
            index_cache=index,
            index_scale=scale if with_scale else None,
        )
    }


def test_dense_codec_moves_the_fp4_index_scale_plane():
    """A store/restore cycle must bring the e8m0 plane back with the keys.

    The planes are zeroed between pack and unpack because that is what the
    cycle this codec serves actually does to them -- the blocks are freed and
    handed to another request before the restore. Asserting round-trip
    equality without the zeroing would pass on a codec that never moved the
    scale plane at all: it would simply still be holding its original bytes.
    """
    import torch

    if not hasattr(torch, "arange"):
        pytest.skip("real torch is unavailable")

    num_blocks = 4
    original = _fp4_index_kv_caches(torch, num_blocks)
    kv_caches = {
        "l0": KVCacheTensor(
            layer_num=0,
            k_cache=original["l0"].k_cache.clone(),
            v_cache=None,
            k_scale=None,
            v_scale=None,
            index_cache=original["l0"].index_cache.clone(),
            index_scale=original["l0"].index_scale.clone(),
        )
    }

    codec = DenseKVByteCodec(kv_caches)

    # Three planes move, not two, and the block price counts all three.
    assert len(codec._segments) == 3
    assert codec.num_blocks == num_blocks
    assert codec.bytes_per_block == sum(
        t.numel() // num_blocks
        for t in (
            kv_caches["l0"].k_cache,
            kv_caches["l0"].index_cache,
            kv_caches["l0"].index_scale,
        )
    )

    _install_fake_fused_chunk_major(codec)
    block_ids = list(range(num_blocks))
    device_buf = torch.empty(
        codec.bytes_per_block * num_blocks, dtype=torch.uint8, device=codec.device
    )
    codec.gpu_to_chunk_major_device_buffer(device_buf, [block_ids])

    # The blocks are reused by someone else before the restore.
    for plane in ("k_cache", "index_cache", "index_scale"):
        getattr(kv_caches["l0"], plane).zero_()

    codec.chunk_major_device_buffer_to_gpu(device_buf, [block_ids])

    for plane in ("k_cache", "index_cache", "index_scale"):
        assert torch.equal(
            getattr(kv_caches["l0"], plane), getattr(original["l0"], plane)
        ), f"{plane} did not survive the store/restore cycle"


def test_dense_codec_orders_the_fp4_scale_plane_after_its_keys():
    """Segment order is the on-disk byte layout, so it is part of the contract.

    Reordering these silently reinterprets every chunk already in a tier that
    `build_page_namespace` still considers the same domain -- the namespace
    document has no segment order in it. A reorder has to bump
    `PAGE_LAYOUT_VERSION`, and this is what makes that deliberate.
    """
    import torch

    if not hasattr(torch, "arange"):
        pytest.skip("real torch is unavailable")

    kv_caches = _fp4_index_kv_caches(torch, 4)
    codec = DenseKVByteCodec(kv_caches)

    layer = kv_caches["l0"]
    assert [s.data_ptr() for s in codec._segments] == [
        layer.k_cache.data_ptr(),
        layer.index_cache.data_ptr(),
        layer.index_scale.data_ptr(),
    ]


def test_dense_codec_fp8_indexer_layout_is_unchanged():
    """FP8 has one index plane and must keep the byte layout it already has.

    `index_scale` is None on every non-FP4 layer, and the FP8 caches already
    written to a tier have to stay readable.
    """
    import torch

    if not hasattr(torch, "arange"):
        pytest.skip("real torch is unavailable")

    kv_caches = _fp4_index_kv_caches(torch, 4, with_scale=False)
    codec = DenseKVByteCodec(kv_caches)

    layer = kv_caches["l0"]
    assert len(codec._segments) == 2
    assert codec.bytes_per_block == (
        layer.k_cache.numel() // 4 + layer.index_cache.numel() // 4
    )


def test_dense_codec_keeps_qsa_side_caches_and_ignores_absent_ones():
    import torch

    if not hasattr(torch, "arange"):
        pytest.skip("real torch is unavailable")

    blocks = 4
    k = torch.zeros(blocks, 8, dtype=torch.bfloat16)
    v = torch.zeros(blocks, 8, dtype=torch.bfloat16)
    raw = torch.zeros(blocks, 4, dtype=torch.bfloat16)
    comp = torch.zeros(blocks, 2, dtype=torch.bfloat16)
    qsa = KVCacheTensor(
        layer_num=0,
        k_cache=k,
        v_cache=v,
    )
    qsa.extra_planes = (("index_raw", raw), ("index_compressed", comp))
    plain = KVCacheTensor(layer_num=1, k_cache=k, v_cache=v)
    qsa_codec = DenseKVByteCodec({"qsa": qsa}, num_blocks=blocks)
    plain_codec = DenseKVByteCodec({"mha": plain}, num_blocks=blocks)
    assert qsa_codec.bytes_per_block == (8 + 8 + 4 + 2) * 2
    assert plain_codec.bytes_per_block == (8 + 8) * 2


def _block_planes(blocks, *widths):
    import torch

    return [torch.zeros(blocks, width, dtype=torch.uint8) for width in widths]


def test_mp_page_layout_publishes_qsa_side_planes_by_name():
    """The vLLM MP publisher names each extra plane after its field, whichever
    of them a layer's formats leave out, and a layer with none publishes only
    its KV."""
    import torch

    if not hasattr(torch, "arange"):
        pytest.skip("real torch is unavailable")
    from atom.plugin.vllm.kv_transfer.mp_page_layout import build_mp_transfer_tensors

    blocks = 4
    k, v, raw, comp, scale, latent = _block_planes(blocks, 8, 8, 4, 2, 1, 8)
    # No `rope_positions`: the layout has no image input.
    qsa = KVCacheTensor(
        layer_num=0,
        k_cache=k,
        v_cache=v,
    )
    qsa.extra_planes = (
        ("index_raw", raw),
        ("index_compressed", comp),
        ("index_compressed_scale", scale),
    )
    mla = KVCacheTensor(layer_num=1, k_cache=latent)
    pages = build_mp_transfer_tensors([qsa, mla], num_blocks=blocks).pages
    assert [page.region.semantic_role for page in pages] == [
        "L0000.k_cache",
        "L0000.v_cache",
        "L0000.index_raw",
        "L0000.index_compressed",
        "L0000.index_compressed_scale",
        "L0001.k_cache",
    ]


def test_every_qsa_side_plane_is_published_under_its_own_name():
    """LMCache keys a layer's MP regions by these roles: each QSA side plane
    publishes under its own name."""
    import torch

    if not hasattr(torch, "arange"):
        pytest.skip("real torch is unavailable")
    from atom.plugin.vllm.kv_transfer.mp_page_layout import build_mp_transfer_tensors

    names = (
        "index_raw",
        "index_compressed",
        "rope_positions",
        "index_compressed_scale",
    )
    blocks = 4
    k, v, *sides = _block_planes(blocks, 8, 8, 4, 2, 3, 1)
    tensor = KVCacheTensor(layer_num=0, k_cache=k, v_cache=v)
    tensor.extra_planes = tuple(zip(names, sides))
    pages = build_mp_transfer_tensors([tensor], num_blocks=blocks).pages
    assert [page.region.semantic_role for page in pages] == [
        "L0000.k_cache",
        "L0000.v_cache",
        *(f"L0000.{name}" for name in names),
    ]


def test_mp_page_layout_refuses_an_extra_plane_it_cannot_name():
    import torch

    if not hasattr(torch, "arange"):
        pytest.skip("real torch is unavailable")
    from atom.plugin.vllm.kv_transfer.mp_page_layout import build_mp_transfer_tensors

    k, other = _block_planes(4, 8, 2)
    tensor = KVCacheTensor(layer_num=0, k_cache=k)
    tensor.extra_planes = (("other", other),)
    with pytest.raises(ValueError, match="other"):
        build_mp_transfer_tensors([tensor], num_blocks=4)


def test_lmcache_connector_maps_dcp_ranges_on_virtual_block_grid():
    import torch

    if not hasattr(torch, "arange"):
        pytest.skip("real torch is unavailable")

    kv_caches = {
        "l0": KVCacheTensor(
            layer_num=0,
            k_cache=torch.arange(6 * 2, dtype=torch.uint8).reshape(6, 2),
            v_cache=torch.arange(6 * 2, dtype=torch.uint8).reshape(6, 2),
            k_scale=None,
            v_scale=None,
        )
    }
    codec = DenseKVByteCodec(kv_caches)
    connector = BlockGPUConnector(
        codec,
        block_size=4,
        virtual_block_size=8,
        chunk_size=16,
    )

    assert connector._ranges_to_block_ids(
        [8],
        [24],
        block_ids=[10, 11, 12, 13],
    ) == [[11, 12]]
    assert connector.gpu_staging_chunk_bytes == 2 * codec.bytes_per_block


@pytest.mark.parametrize(
    ("first_stream_name", "second_stream_name"),
    [("pack", "copy"), ("copy", "pack")],
)
def test_staged_pipeline_allocates_on_first_consumer_stream(
    first_stream_name,
    second_stream_name,
):
    from atom.kv_transfer.offload.atom_lmcache_staging import (
        _PipelineStage,
        run_staged_pipeline,
    )

    trace = []

    class _FakeStream:
        def __init__(self, name):
            self.name = name

        def wait_event(self, event):
            trace.append(("wait", self.name, event.name))

        def synchronize(self):
            trace.append(("synchronize", self.name))

    class _FakeEvent:
        def __init__(self, name):
            self.name = name

        def record(self, stream):
            trace.append(("record", self.name, stream.name))

        def synchronize(self):
            trace.append(("host_wait", self.name))

    class _StreamContext:
        def __init__(self, state, stream):
            self.state = state
            self.stream = stream

        def __enter__(self):
            assert self.state.current_stream is None
            self.state.current_stream = self.stream
            trace.append(("enter", self.stream.name))

        def __exit__(self, *_args):
            trace.append(("exit", self.stream.name))
            self.state.current_stream = None

    class _FakeState:
        def begin_transfer(self):
            pass

        def __init__(self):
            self.current_stream = None
            self.staging_buffer = SimpleNamespace(
                tensor=None,
                ready_event=_FakeEvent("ready"),
                free_event=_FakeEvent("free"),
                free_event_valid=False,
            )

        def stream_ctx(self, stream):
            return _StreamContext(self, stream)

    state = _FakeState()
    first_stream = _FakeStream(first_stream_name)
    second_stream = _FakeStream(second_stream_name)
    device_buf = object()

    def ensure_buffer(_staging_buffer, nbytes):
        assert nbytes == 8
        assert state.current_stream is first_stream
        trace.append(("ensure", state.current_stream.name))
        return device_buf

    def run_stage(stage_name, expected_stream, _group, actual_buf):
        assert state.current_stream is expected_stream
        assert actual_buf is device_buf
        trace.append(("run", stage_name, state.current_stream.name))

    run_staged_pipeline(
        state,
        [SimpleNamespace(nbytes=8)],
        stage_a=_PipelineStage(
            first_stream,
            lambda group, buf: run_stage("a", first_stream, group, buf),
        ),
        stage_b=_PipelineStage(
            second_stream,
            lambda group, buf: run_stage("b", second_stream, group, buf),
        ),
        ensure_buffer=ensure_buffer,
        group_nbytes=lambda group: group.nbytes,
    )

    assert trace[:3] == [
        ("enter", first_stream_name),
        ("ensure", first_stream_name),
        ("run", "a", first_stream_name),
    ]
    assert ("run", "b", second_stream_name) in trace


@pytest.mark.parametrize("shared_stream", [True, False])
def test_staged_pipeline_skips_the_handshake_on_a_shared_stream(shared_stream):
    """One stream orders the stages itself, so it must issue no event calls.

    Not a cosmetic saving: every one of those calls enters the GPU runtime and
    releases the GIL, and it is charged once per staging group.
    """
    from atom.kv_transfer.offload.atom_lmcache_staging import (
        _PipelineStage,
        run_staged_pipeline,
    )

    calls = []

    class _FakeStream:
        def __init__(self, name):
            self.name = name

        def wait_event(self, event):
            calls.append(("wait", event.name))

        def synchronize(self):
            pass

    class _FakeEvent:
        def __init__(self, name):
            self.name = name

        def record(self, stream):
            calls.append(("record", self.name))

        def synchronize(self):
            calls.append(("host_wait", self.name))

    class _FakeState:
        def begin_transfer(self):
            pass

        def __init__(self):
            self.staging_buffer = SimpleNamespace(
                tensor=None,
                ready_event=_FakeEvent("ready"),
                free_event=_FakeEvent("free"),
                free_event_valid=False,
            )

        def stream_ctx(self, stream):
            return nullcontext()

    state = _FakeState()
    pack = _FakeStream("pack")
    copy = pack if shared_stream else _FakeStream("copy")
    ran = []

    # Three groups: the free-event wait only appears from the second onwards,
    # so a single group would not distinguish the two modes.
    run_staged_pipeline(
        state,
        [SimpleNamespace(nbytes=8) for _ in range(3)],
        stage_a=_PipelineStage(pack, lambda group, buf: ran.append("a")),
        stage_b=_PipelineStage(copy, lambda group, buf: ran.append("b")),
        ensure_buffer=lambda _buffer, _nbytes: object(),
        group_nbytes=lambda group: group.nbytes,
    )

    assert ran == ["a", "b"] * 3
    if shared_stream:
        assert calls == []
        # A recorded-event flag that outlived its event would gate a later
        # transfer on something that was never recorded.
        assert state.staging_buffer.free_event_valid is False
    else:
        assert calls == [
            ("record", "ready"),
            ("wait", "ready"),
            ("record", "free"),
            ("wait", "free"),
            ("record", "ready"),
            ("wait", "ready"),
            ("record", "free"),
            ("wait", "free"),
            ("record", "ready"),
            ("wait", "ready"),
            ("record", "free"),
        ]
        assert state.staging_buffer.free_event_valid is True


def _exception_pipeline(monkeypatch, direction: str, *, failed_stream: str | None):
    import torch

    class _FakeStream:
        def __init__(self, name: str) -> None:
            self.name = name
            self.fail_sync = name == failed_stream
            self.sync_calls = 0

        def wait_event(self, event) -> None:
            pass

        def synchronize(self) -> None:
            self.sync_calls += 1
            if self.fail_sync:
                raise RuntimeError(f"{self.name} fence failed")

    class _FakeEvent:
        def __init__(self) -> None:
            self.record_calls = 0

        def record(self, stream) -> None:
            self.record_calls += 1

        def synchronize(self) -> None:
            pass

    class _FakeState:
        def begin_transfer(self):
            pass

        def __init__(self) -> None:
            self.pack_stream = _FakeStream("pack")
            self.copy_stream = _FakeStream("copy")
            self.staging_buffer = SimpleNamespace(
                tensor=None,
                ready_event=_FakeEvent(),
                free_event=_FakeEvent(),
                free_event_valid=False,
            )

        def stream_ctx(self, stream):
            return nullcontext()

    callback_calls = 0
    raise_on_second_group = True

    def _maybe_raise(device_buf, block_id_groups, stream=None):
        nonlocal callback_calls
        callback_calls += 1
        if raise_on_second_group and callback_calls == 2:
            raise RuntimeError(f"second {direction} group failed")

    codec = SimpleNamespace(
        device=torch.device("cpu"),
        num_blocks=2,
        bytes_per_block=1,
        has_fused_chunk_major_staging=True,
        gpu_to_chunk_major_device_buffer=_maybe_raise,
        chunk_major_device_buffer_to_gpu=_maybe_raise,
    )
    connector = BlockGPUConnector(codec, block_size=1, chunk_size=1)
    connector._release_gpu_staging_after_transfer = False
    monkeypatch.setattr(connector, "_assert_fused_chunk_major_available", lambda: None)
    state = _FakeState()

    def _groups(count: int):
        return [
            SimpleNamespace(
                chunks=[
                    SimpleNamespace(
                        block_ids=[index],
                        nbytes=1,
                        tensor=torch.zeros(1, dtype=torch.uint8),
                    )
                ],
                nbytes=1,
            )
            for index in range(count)
        ]

    current_groups = _groups(2)
    monkeypatch.setattr(
        connector,
        "_prepare_transfer",
        lambda *args, **kwargs: (state, current_groups),
    )
    ensured_tensors = []
    original_ensure = connector._ensure_staging_buffer

    def _ensure(staging_buffer, nbytes):
        device_buf = original_ensure(staging_buffer, nbytes)
        ensured_tensors.append(staging_buffer.tensor)
        return device_buf

    monkeypatch.setattr(connector, "_ensure_staging_buffer", _ensure)

    def _invoke() -> None:
        if direction == "save":
            connector.batched_from_gpu([], [], [])
        else:
            connector.batched_to_gpu([], [], [])

    def _prepare_retry() -> None:
        nonlocal current_groups, raise_on_second_group
        current_groups = _groups(1)
        raise_on_second_group = False

    return SimpleNamespace(
        connector=connector,
        state=state,
        invoke=_invoke,
        prepare_retry=_prepare_retry,
        ensured_tensors=ensured_tensors,
    )


@pytest.mark.parametrize("direction", ["save", "load"])
def test_pipeline_exception_successful_fences_allow_safe_buffer_reuse(
    monkeypatch,
    direction,
):
    case = _exception_pipeline(monkeypatch, direction, failed_stream=None)

    with pytest.raises(RuntimeError, match=f"second {direction} group failed"):
        case.invoke()

    old_tensor = case.ensured_tensors[0]
    assert case.state.staging_buffer.free_event.record_calls == 1
    assert case.state.pack_stream.sync_calls == 1
    assert case.state.copy_stream.sync_calls == 1
    assert case.state.staging_buffer.tensor is old_tensor
    assert case.state.staging_buffer.free_event_valid is False
    assert case.connector._quarantined_staging_tensors == []

    case.prepare_retry()
    case.invoke()

    assert case.ensured_tensors[-1] is old_tensor


@pytest.mark.parametrize(
    ("direction", "failed_stream"),
    [("save", "pack"), ("load", "copy")],
)
def test_pipeline_exception_failed_fence_quarantines_even_in_release_mode(
    monkeypatch,
    direction,
    failed_stream,
):
    case = _exception_pipeline(monkeypatch, direction, failed_stream=failed_stream)
    case.connector._release_gpu_staging_after_transfer = True

    with pytest.raises(RuntimeError, match=f"second {direction} group failed"):
        case.invoke()

    old_tensor = case.ensured_tensors[0]
    assert case.state.staging_buffer.free_event.record_calls == 1
    assert case.state.pack_stream.sync_calls == 1
    assert case.state.copy_stream.sync_calls == 1
    assert case.state.staging_buffer.tensor is None
    assert case.state.staging_buffer.free_event_valid is False
    assert len(case.connector._quarantined_staging_tensors) == 1
    assert case.connector._quarantined_staging_tensors[0] is old_tensor

    case.state.pack_stream.fail_sync = False
    case.state.copy_stream.fail_sync = False
    case.prepare_retry()
    case.invoke()

    assert case.ensured_tensors[-1] is not old_tensor
    assert case.state.staging_buffer.tensor is None
    assert case.connector._quarantined_staging_tensors[0] is old_tensor


def test_lmcache_connector_fused_chunk_fastpath_uses_chunk_major(monkeypatch):
    import torch

    if not hasattr(torch, "arange"):
        pytest.skip("real torch is unavailable")
    # The fast path under test runs its copies inside `torch.cuda.stream()`,
    # so it needs a device even though what it asserts is a layout.
    if not torch.cuda.is_available():
        pytest.skip("ROCm GPU required")

    # Force two physical pipeline groups so Dense must prepare all groups in
    # one metadata upload and launch each group by index.
    monkeypatch.setenv("OFFLOAD_GPU_STAGING_CHUNKS", "1")
    original = {
        "l0": KVCacheTensor(
            layer_num=0,
            k_cache=torch.arange(6 * 2, dtype=torch.uint8).reshape(6, 2),
            v_cache=(torch.arange(6 * 3, dtype=torch.uint8).reshape(6, 3) + 51),
            k_scale=None,
            v_scale=None,
        )
    }
    kv_caches = {
        "l0": KVCacheTensor(
            layer_num=0,
            k_cache=original["l0"].k_cache.clone(),
            v_cache=original["l0"].v_cache.clone(),
            k_scale=None,
            v_scale=None,
        )
    }
    codec = DenseKVByteCodec(kv_caches)
    connector = BlockGPUConnector(codec, block_size=4, chunk_size=8)
    _install_fake_fused_chunk_major(codec)
    fused = codec._fused_kv_staging
    monkeypatch.setattr(connector, "_assert_fused_chunk_major_available", lambda: None)

    buffer_requests = []
    orig_ensure_staging_buffer = connector._ensure_staging_buffer

    def _ensure_staging_buffer(staging_buffer, nbytes):
        device_buf = orig_ensure_staging_buffer(staging_buffer, nbytes)
        buffer_requests.append((nbytes, int(staging_buffer.tensor.numel())))
        return device_buf

    monkeypatch.setattr(connector, "_ensure_staging_buffer", _ensure_staging_buffer)

    class _FakeState:
        def begin_transfer(self):
            pass

        def __init__(self) -> None:
            # Real streams and events, not doubles: the connector hands these
            # to `torch.cuda.stream()` and to `Stream.wait_event`, which read a
            # good deal more of those protocols than a double is worth
            # reimplementing (device, stream_id, Event.wait ...). Nothing this
            # test asserts needs them recorded.
            self.pack_stream = torch.cuda.Stream()
            self.copy_stream = torch.cuda.Stream()
            self.staging_buffer = SimpleNamespace(
                tensor=None,
                ready_event=torch.cuda.Event(),
                free_event=torch.cuda.Event(),
                free_event_valid=False,
            )

        def stream_ctx(self, stream):
            return nullcontext()

    fake_state = _FakeState()
    monkeypatch.setattr(connector, "_thread_state", lambda: fake_state)
    memory_objs = [
        SimpleNamespace(
            tensor=torch.empty(2 * codec.bytes_per_block, dtype=torch.uint8)
        ),
        SimpleNamespace(
            tensor=torch.empty(1 * codec.bytes_per_block, dtype=torch.uint8)
        ),
    ]

    connector.batched_from_gpu(
        memory_objs,
        [4, 12],
        [12, 16],
        block_ids=[0, 1, 2, 3, 4, 5],
    )

    expected0 = torch.cat(
        [
            original["l0"].k_cache[[1, 2]].reshape(-1),
            original["l0"].v_cache[[1, 2]].reshape(-1),
        ]
    )
    expected1 = torch.cat(
        [
            original["l0"].k_cache[[3]].reshape(-1),
            original["l0"].v_cache[[3]].reshape(-1),
        ]
    )
    # Save staging is tail-to-head, but every MemoryObj still receives the
    # bytes for its original exact range.
    assert fused.prepared_groups == [(((1,), (3,)), ((2,), (1, 2)))]
    assert fused.prepared_pack_indices == [0, 1]
    assert all(nbytes <= 2 * codec.bytes_per_block for nbytes, _ in buffer_requests)
    assert all(capacity == 2 * codec.bytes_per_block for _, capacity in buffer_requests)
    assert torch.equal(memory_objs[0].tensor, expected0)
    assert torch.equal(memory_objs[1].tensor, expected1)

    kv_caches["l0"].k_cache.zero_()
    kv_caches["l0"].v_cache.zero_()
    connector.batched_to_gpu(
        memory_objs,
        [4, 12],
        [12, 16],
        block_ids=[0, 1, 2, 3, 4, 5],
    )

    # Load/retrieve remains in ordinary head-to-tail order.
    assert fused.prepared_groups == [
        (((1,), (3,)), ((2,), (1, 2))),
        (((2,), (1, 2)), ((1,), (3,))),
    ]
    assert fused.prepared_unpack_indices == [0, 1]
    for bid in [1, 2, 3]:
        assert torch.equal(kv_caches["l0"].k_cache[bid], original["l0"].k_cache[bid])
        assert torch.equal(kv_caches["l0"].v_cache[bid], original["l0"].v_cache[bid])
    assert torch.count_nonzero(kv_caches["l0"].k_cache[0]) == 0
    assert torch.count_nonzero(kv_caches["l0"].v_cache[0]) == 0
    stats = connector.last_transfer_stats()
    assert stats["batch_block_ids_enabled"] == 1
    assert stats["batch_id_groups"] == 2
    assert stats["batch_id_uploads"] == 1


def test_lmcache_connector_requires_fused_chunk_major_staging():
    import torch

    if not hasattr(torch, "arange"):
        pytest.skip("real torch is unavailable")

    kv_caches = {
        "l0": KVCacheTensor(
            layer_num=0,
            k_cache=torch.arange(4 * 2, dtype=torch.uint8).reshape(4, 2),
            v_cache=(torch.arange(4 * 3, dtype=torch.uint8).reshape(4, 3) + 51),
            k_scale=None,
            v_scale=None,
        )
    }
    codec = DenseKVByteCodec(kv_caches)
    connector = BlockGPUConnector(codec, block_size=4, chunk_size=8)
    memory_objs = [
        SimpleNamespace(
            tensor=torch.empty(2 * codec.bytes_per_block, dtype=torch.uint8)
        )
    ]

    with pytest.raises(RuntimeError, match="requires Triton fused"):
        connector.batched_from_gpu(
            memory_objs,
            [0],
            [8],
            block_ids=list(range(4)),
        )


def test_lmcache_connector_rejects_oversized_memory_obj():
    import torch

    if not hasattr(torch, "arange"):
        pytest.skip("real torch is unavailable")

    kv_caches = {
        "l0": KVCacheTensor(
            layer_num=0,
            k_cache=torch.arange(4 * 2, dtype=torch.uint8).reshape(4, 2),
            v_cache=(torch.arange(4 * 3, dtype=torch.uint8).reshape(4, 3) + 51),
            k_scale=None,
            v_scale=None,
        )
    }
    codec = DenseKVByteCodec(kv_caches)
    connector = BlockGPUConnector(codec, block_size=4, chunk_size=4)
    memory_obj = SimpleNamespace(
        tensor=torch.empty(2 * codec.bytes_per_block, dtype=torch.uint8)
    )

    with pytest.raises(ValueError, match="single MemoryObj exceeds"):
        connector.batched_from_gpu(
            [memory_obj],
            [0],
            [8],
            block_ids=list(range(4)),
        )


def test_lmcache_connector_respects_staging_buffer_chunks_env(monkeypatch):
    import torch

    if not hasattr(torch, "arange"):
        pytest.skip("real torch is unavailable")

    monkeypatch.setenv("OFFLOAD_GPU_STAGING_CHUNKS", "3")
    kv_caches = {
        "l0": KVCacheTensor(
            layer_num=0,
            k_cache=torch.arange(2 * 2, dtype=torch.uint8).reshape(2, 2),
            v_cache=torch.arange(2 * 3, dtype=torch.uint8).reshape(2, 3),
            k_scale=None,
            v_scale=None,
        )
    }
    codec = DenseKVByteCodec(kv_caches)
    connector = BlockGPUConnector(codec, block_size=4, chunk_size=4)

    assert connector.gpu_staging_buffer_chunks == 3
    assert connector.gpu_staging_buffer_bytes == 3 * connector.gpu_staging_chunk_bytes
    assert connector._thread_state().staging_buffer.tensor is None


def _tiny_staging_codec():
    """A codec with one block per LMCache chunk and a very small chunk."""
    import torch

    kv_caches = {
        "l0": KVCacheTensor(
            layer_num=0,
            k_cache=torch.arange(2 * 2, dtype=torch.uint8).reshape(2, 2),
            v_cache=torch.arange(2 * 3, dtype=torch.uint8).reshape(2, 3),
            k_scale=None,
            v_scale=None,
        )
    }
    return DenseKVByteCodec(kv_caches)


def _clear_staging_env(monkeypatch):
    monkeypatch.delenv("OFFLOAD_GPU_STAGING_CHUNKS", raising=False)
    monkeypatch.delenv("OFFLOAD_GPU_STAGING_MAX_BYTES", raising=False)


def test_default_staging_buffer_is_sized_in_bytes_not_chunks(monkeypatch):
    """The default buys a fixed number of bytes, whatever a chunk happens to be.

    This is the whole point of the byte-denominated default: two KV geometries
    with different bytes-per-chunk must end up with the same buffer size, not
    the same chunk count.
    """
    import torch

    if not hasattr(torch, "arange"):
        pytest.skip("real torch is unavailable")

    _clear_staging_env(monkeypatch)
    codec = _tiny_staging_codec()
    chunk_bytes = codec.bytes_per_block  # block_size == chunk_size below
    monkeypatch.setattr(
        _block_gpu_connector, "_DEFAULT_GPU_STAGING_BYTES", 4 * chunk_bytes
    )

    connector = BlockGPUConnector(codec, block_size=4, chunk_size=4)

    assert connector.gpu_staging_chunk_bytes == chunk_bytes
    assert connector.gpu_staging_buffer_chunks == 4
    assert connector.gpu_staging_buffer_bytes == 4 * chunk_bytes


def test_default_staging_buffer_never_drops_below_two_chunks(monkeypatch):
    """A geometry whose single chunk already exceeds the target keeps two.

    The byte target raises the floor for small-chunk models; it must not cut
    large-chunk models down to a single chunk, which would be worse than the
    chunk-denominated default they have today.
    """
    import torch

    if not hasattr(torch, "arange"):
        pytest.skip("real torch is unavailable")

    _clear_staging_env(monkeypatch)
    codec = _tiny_staging_codec()
    monkeypatch.setattr(
        _block_gpu_connector, "_DEFAULT_GPU_STAGING_BYTES", codec.bytes_per_block // 2
    )

    connector = BlockGPUConnector(codec, block_size=4, chunk_size=4)

    assert connector.gpu_staging_buffer_chunks == 2


def test_default_staging_buffer_chunk_count_is_capped(monkeypatch):
    """A tiny chunk must not turn the byte target into an unbounded count.

    The buffer is allocated at its full size, so the chunk count is what bounds
    per-group work; without a cap a geometry with a very small chunk would ask
    for millions of them.
    """
    import torch

    if not hasattr(torch, "arange"):
        pytest.skip("real torch is unavailable")

    _clear_staging_env(monkeypatch)
    codec = _tiny_staging_codec()
    monkeypatch.setattr(_block_gpu_connector, "_DEFAULT_GPU_STAGING_BYTES", 1 << 30)

    connector = BlockGPUConnector(codec, block_size=4, chunk_size=4)

    assert (
        connector.gpu_staging_buffer_chunks
        == _block_gpu_connector._MAX_DEFAULT_GPU_STAGING_CHUNKS
    )


def test_codec_chunk_major_device_buffer_layout():
    import torch

    if not hasattr(torch, "arange"):
        pytest.skip("real torch is unavailable")

    original = {
        "l0": KVCacheTensor(
            layer_num=0,
            k_cache=torch.arange(4 * 2, dtype=torch.uint8).reshape(4, 2),
            v_cache=(torch.arange(4 * 3, dtype=torch.uint8).reshape(4, 3) + 51),
            k_scale=None,
            v_scale=None,
        )
    }
    kv_caches = {
        "l0": KVCacheTensor(
            layer_num=0,
            k_cache=original["l0"].k_cache.clone(),
            v_cache=original["l0"].v_cache.clone(),
            k_scale=None,
            v_scale=None,
        )
    }
    codec = DenseKVByteCodec(kv_caches)
    _install_fake_fused_chunk_major(codec)
    block_id_groups = [[0, 1], [2, 3]]
    device_buf = torch.empty(
        4 * codec.bytes_per_block,
        dtype=torch.uint8,
        device=codec.device,
    )

    codec.gpu_to_chunk_major_device_buffer(device_buf, block_id_groups)

    expected = torch.cat(
        [
            original["l0"].k_cache[[0, 1]].reshape(-1),
            original["l0"].v_cache[[0, 1]].reshape(-1),
            original["l0"].k_cache[[2, 3]].reshape(-1),
            original["l0"].v_cache[[2, 3]].reshape(-1),
        ]
    )
    assert torch.equal(device_buf.cpu(), expected.cpu())

    kv_caches["l0"].k_cache.zero_()
    kv_caches["l0"].v_cache.zero_()
    codec.chunk_major_device_buffer_to_gpu(device_buf, block_id_groups)

    assert torch.equal(kv_caches["l0"].k_cache, original["l0"].k_cache)
    assert torch.equal(kv_caches["l0"].v_cache, original["l0"].v_cache)


def test_codec_chunk_major_handles_tail_and_sparse_blocks():
    import torch

    if not hasattr(torch, "arange"):
        pytest.skip("real torch is unavailable")

    original = {
        "l0": KVCacheTensor(
            layer_num=0,
            k_cache=torch.arange(6 * 2, dtype=torch.uint8).reshape(6, 2),
            v_cache=(torch.arange(6 * 4, dtype=torch.uint8).reshape(6, 4) + 31),
            k_scale=(torch.arange(6, dtype=torch.uint8).reshape(6, 1) + 101),
            v_scale=None,
        ),
        "l1": KVCacheTensor(
            layer_num=1,
            k_cache=(torch.arange(6 * 3, dtype=torch.uint8).reshape(6, 3) + 151),
            v_cache=(torch.arange(6 * 2, dtype=torch.uint8).reshape(6, 2) + 201),
            k_scale=None,
            v_scale=None,
        ),
    }
    kv_caches = {
        name: KVCacheTensor(
            layer_num=layer.layer_num,
            k_cache=layer.k_cache.clone(),
            v_cache=layer.v_cache.clone(),
            k_scale=layer.k_scale.clone() if layer.k_scale is not None else None,
            v_scale=None,
        )
        for name, layer in original.items()
    }
    codec = DenseKVByteCodec(kv_caches)
    _install_fake_fused_chunk_major(codec)
    block_id_groups = [[4, 1, 3], [0]]
    device_buf = torch.empty(
        4 * codec.bytes_per_block,
        dtype=torch.uint8,
        device=codec.device,
    )

    codec.gpu_to_chunk_major_device_buffer(device_buf, block_id_groups)
    for layer in kv_caches.values():
        layer.k_cache.zero_()
        layer.v_cache.zero_()
        if layer.k_scale is not None:
            layer.k_scale.zero_()
    codec.chunk_major_device_buffer_to_gpu(device_buf, block_id_groups)

    for name, layer in kv_caches.items():
        src = original[name]
        for bid in [4, 1, 3, 0]:
            assert torch.equal(layer.k_cache[bid], src.k_cache[bid])
            assert torch.equal(layer.v_cache[bid], src.v_cache[bid])
            if layer.k_scale is not None:
                assert torch.equal(layer.k_scale[bid], src.k_scale[bid])


def test_codec_chunk_major_rejects_duplicate_block_ids():
    import torch

    if not hasattr(torch, "arange"):
        pytest.skip("real torch is unavailable")

    kv_caches = {
        "l0": KVCacheTensor(
            layer_num=0,
            k_cache=torch.arange(4 * 2, dtype=torch.uint8).reshape(4, 2),
            v_cache=torch.arange(4 * 2, dtype=torch.uint8).reshape(4, 2),
            k_scale=None,
            v_scale=None,
        )
    }
    codec = DenseKVByteCodec(kv_caches)
    device_buf = torch.empty(3 * codec.bytes_per_block, dtype=torch.uint8)

    with pytest.raises(ValueError, match="duplicate block ids"):
        codec.gpu_to_chunk_major_device_buffer(device_buf, [[0, 1], [1]])


def test_dense_prepared_ids_preserve_per_pipeline_group_validation():
    import torch

    if not hasattr(torch, "arange"):
        pytest.skip("real torch is unavailable")

    kv_caches = {
        "l0": KVCacheTensor(
            layer_num=0,
            k_cache=torch.arange(4 * 2, dtype=torch.uint8).reshape(4, 2),
            v_cache=torch.arange(4 * 2, dtype=torch.uint8).reshape(4, 2),
            k_scale=None,
            v_scale=None,
        )
    }
    codec = DenseKVByteCodec(kv_caches)
    _install_fake_fused_chunk_major(codec)
    stream = object()

    # A physical block may recur after the preceding pipeline group has been
    # fenced/reused, matching the legacy per-group validation contract.
    owner = codec.prepare_block_id_groups(
        [[[0, 1]], [[1, 2]]], device=codec.device, stream=stream
    )
    assert owner.group_count == 2
    assert owner.upload_count == 1
    assert codec._fused_kv_staging.prepared_groups == [(((2,), (0, 1)), ((2,), (1, 2)))]

    # Repetition inside one pipeline group is still rejected before upload.
    with pytest.raises(ValueError, match="duplicate block ids"):
        codec.prepare_block_id_groups(
            [[[0, 1], [1]]], device=codec.device, stream=stream
        )
    assert len(codec._fused_kv_staging.prepared_groups) == 1


def test_scheduler_alignment_uses_dcp_hash_blocks_and_lmcache_chunks(monkeypatch):
    monkeypatch.setattr(
        offcfg,
        "build_lmcache_config",
        lambda _config: SimpleNamespace(chunk_size=24),
    )
    monkeypatch.setattr(offcfg, "build_lmcache_metadata", lambda *_args: object())
    config = with_min_load(
        SimpleNamespace(
            kv_transfer_config={},
            kv_cache_block_size=4,
            decode_context_parallel_size=2,
            state_checkpoint_interval_tokens=16,
            tensor_parallel_size=1,
        )
    )

    sched = LMCacheOffloadConnectorScheduler(config)

    assert sched.hash_block_size == 8
    assert sched.resume_alignment == 24
    assert sched.sidecar_interval == 48


def test_scheduler_snaps_checkpoint_interval_before_sidecar_cadence(monkeypatch):
    monkeypatch.setattr(
        offcfg,
        "build_lmcache_config",
        lambda _config: SimpleNamespace(chunk_size=24),
    )
    monkeypatch.setattr(offcfg, "build_lmcache_metadata", lambda *_args: object())
    config = with_min_load(
        SimpleNamespace(
            kv_transfer_config={},
            kv_cache_block_size=4,
            decode_context_parallel_size=2,
            state_checkpoint_interval_tokens=25,
            tensor_parallel_size=1,
        )
    )

    sched = LMCacheOffloadConnectorScheduler(config)

    assert sched.hash_block_size == 8
    assert sched.resume_alignment == 24
    assert sched.sidecar_interval == 24


def test_zero_checkpoint_interval_keeps_terminal_alignment(monkeypatch):
    monkeypatch.setattr(
        offcfg,
        "build_lmcache_config",
        lambda _config: SimpleNamespace(chunk_size=24),
    )
    monkeypatch.setattr(offcfg, "build_lmcache_metadata", lambda *_args: object())
    config = with_min_load(
        SimpleNamespace(
            kv_transfer_config={},
            kv_cache_block_size=4,
            decode_context_parallel_size=2,
            state_checkpoint_interval_tokens=0,
            tensor_parallel_size=1,
        )
    )

    sched = LMCacheOffloadConnectorScheduler(config)

    assert sched.resume_alignment == 24
    assert sched.sidecar_interval == 0


def test_dsv4_scheduler_invalid_lmcache_config_fails_fast(monkeypatch):
    def invalid_config(_config=None):
        raise ValueError("invalid LMCache storage")

    monkeypatch.setattr(offcfg, "build_lmcache_config", invalid_config)
    config = with_min_load(
        SimpleNamespace(
            kv_transfer_config={},
            kv_cache_block_size=4,
            decode_context_parallel_size=2,
            tensor_parallel_size=1,
        )
    )

    with pytest.raises(ValueError, match="invalid LMCache storage"):
        LMCacheOffloadConnectorScheduler(config)


def test_dsv4_scheduler_invalid_lmcache_metadata_fails_fast(monkeypatch):
    monkeypatch.setattr(
        offcfg,
        "build_lmcache_config",
        lambda _config: SimpleNamespace(chunk_size=24),
    )

    def invalid_metadata(*_args):
        raise ValueError("invalid LMCache TP geometry")

    monkeypatch.setattr(offcfg, "build_lmcache_metadata", invalid_metadata)
    config = with_min_load(
        SimpleNamespace(
            kv_transfer_config={},
            kv_cache_block_size=4,
            decode_context_parallel_size=2,
            tensor_parallel_size=1,
        )
    )

    with pytest.raises(ValueError, match="invalid LMCache TP geometry"):
        LMCacheOffloadConnectorScheduler(config)


def test_dsv4_scheduler_rejects_fractional_lmcache_chunk(monkeypatch):
    monkeypatch.setattr(
        offcfg,
        "build_lmcache_config",
        lambda _config: SimpleNamespace(chunk_size=24.5),
    )
    config = with_min_load(
        SimpleNamespace(
            kv_transfer_config={},
            kv_cache_block_size=4,
            decode_context_parallel_size=2,
            tensor_parallel_size=1,
        )
    )

    with pytest.raises(ValueError, match="LMCache chunk size must be an integer"):
        LMCacheOffloadConnectorScheduler(config)


@pytest.mark.parametrize(
    "connector_cls",
    [LMCacheOffloadConnector, LMCacheOffloadConnectorScheduler],
)
def test_unknown_kv_role_fails_fast(connector_cls):
    config = with_min_load(
        SimpleNamespace(
            kv_transfer_config={"kv_role": "unknown"},
            kv_cache_block_size=4,
        )
    )

    with pytest.raises(ValueError, match="kv_role"):
        connector_cls(config)


def test_scheduler_producer_role_only_tracks_saves():
    sched = _scheduler()
    sched.kv_role = "kv_producer"
    sched._do_save = True
    sched._do_load = False
    sched._lookup_client = _LookupClient(hit=12)
    seq = SimpleNamespace(
        id=735,
        num_prompt_tokens=16,
        token_ids=list(range(16)),
        num_cached_tokens=0,
        block_table=[1, 2, 3, 4],
        has_per_req_cache=False,
    )

    assert sched.get_num_new_matched_tokens(seq) == (0, False)
    sched.update_state_after_alloc(seq)
    meta = sched.build_connector_meta()

    assert sched._load_specs == {}
    assert [req for req in meta.requests if req.load_spec is not None] == []
    assert "735" in sched._save_tracker


def test_scheduler_consumer_role_only_emits_loads_without_save_deferral():
    sched = _scheduler()
    sched.kv_role = "kv_consumer"
    sched._do_save = False
    sched._do_load = True
    sched._lookup_client = _LookupClient(hit=12)
    seq = SimpleNamespace(
        id=736,
        num_prompt_tokens=16,
        token_ids=list(range(16)),
        num_cached_tokens=0,
        block_table=[1, 2, 3, 4],
        has_per_req_cache=False,
    )

    assert sched.get_num_new_matched_tokens(seq) == (12, True)
    sched.update_state_after_alloc(seq)
    assert sched.should_park_for_load_after_alloc(seq) is True
    meta = sched.build_connector_meta()

    loads = [req for req in meta.requests if req.load_spec is not None]
    assert len(loads) == 1
    assert sched._save_tracker == {}
    assert sched.should_defer_free(seq) is True

    assert sched.load_finished(loads[0].load_operation) is True
    assert sched.should_defer_free(seq) is False


class _CountingLookupClient(_LookupClient):
    """Records who was asked, so a test can count tier round trips."""

    def __init__(self, hit: int) -> None:
        super().__init__(hit)
        self.calls = []

    def lookup(self, token_ids, lookup_id):
        self.calls.append(lookup_id)
        return self.hit


def _consumer_scheduler(hit: int) -> LMCacheOffloadConnectorScheduler:
    sched = _scheduler()
    sched.kv_role = "kv_consumer"
    sched._do_save = False
    sched._do_load = True
    sched._lookup_client = _CountingLookupClient(hit=hit)
    return sched


def _consumer_seq(req_id: int) -> SimpleNamespace:
    return SimpleNamespace(
        id=req_id,
        num_prompt_tokens=16,
        token_ids=list(range(16)),
        num_cached_tokens=0,
        block_table=[1, 2, 3, 4],
        has_per_req_cache=False,
    )


def test_a_request_stuck_in_waiting_is_not_looked_up_every_step():
    """The hybrid scheduler is asked as often as the dense one, and remembers.

    `get_num_new_matched_tokens` runs before allocation, and a request that
    cannot allocate is returned to the head of the waiting queue unchanged --
    so a full KV cache turns one lookup into one lookup per scheduler step,
    each one a prompt copy, a chunk-hash pass and a blocking round trip on the
    scheduler thread. The hit is a property of the prompt, so it is remembered
    and only the transfer pays the tier again.
    """

    sched = _consumer_scheduler(hit=12)
    seq = _consumer_seq(740)

    for _ in range(8):
        assert sched.get_num_new_matched_tokens(seq) == (12, True)

    assert sched._lookup_client.calls == ["740"]
    assert sched.total_lookups_skipped_by_memo == 7


def test_a_dispatched_load_pays_the_tier_once_to_re_take_its_pin():
    """An answer needs no pin; a transfer does.

    `lookup_requests_in_step` is the worker's *unpin* list, so a step that
    answered from the memo holds nothing. That is fine while the request only
    waits, but the step that hands the retrieve to the worker must not read an
    entry nothing is holding -- so the dispatch asks the tier for real, once
    per load actually committed.
    """

    sched = _consumer_scheduler(hit=12)
    seq = _consumer_seq(741)

    for _ in range(4):
        sched.get_num_new_matched_tokens(seq)
    sched.update_state_after_alloc(seq)
    assert sched.should_park_for_load_after_alloc(seq) is True
    meta = sched.build_connector_meta()

    assert len([req for req in meta.requests if req.load_spec is not None]) == 1
    assert sched._lookup_client.calls == ["741", "741"]


def test_a_prefix_the_tier_dropped_is_not_retrieved():
    """The tier may have evicted the prefix while the request waited.

    Nothing notifies this connector of that, which is exactly why the memo is
    bounded rather than trusted. The dispatch confirms: if the tier now holds
    less than the spec promised, the load is dropped and the request prefills,
    which is what would have happened with no tier at all.
    """

    sched = _consumer_scheduler(hit=12)
    seq = _consumer_seq(742)

    sched.get_num_new_matched_tokens(seq)
    sched.update_state_after_alloc(seq)
    assert sched.should_park_for_load_after_alloc(seq) is True
    sched._lookup_client.hit = 4
    meta = sched.build_connector_meta()

    assert [req for req in meta.requests if req.load_spec is not None] == []
    assert "742" not in sched._load_specs


def test_dsv4_a_load_the_tier_lost_stores_the_recomputed_span_back():
    """Evicted between the lookup and the dispatch: the request recomputes
    `[HBM, hit)`, the span the tier no longer holds, so it is saved again
    from the HBM frontier rather than counted as persisted up to the hit."""
    sched = _scheduler()
    sched._lookup_client = _LookupClient(hit=12)
    seq = SimpleNamespace(
        id=744,
        num_prompt_tokens=16,
        token_ids=list(range(16)),
        num_cached_tokens=0,
        block_table=[1, 2, 3, 4],
        has_per_req_cache=False,
    )
    assert sched.get_num_new_matched_tokens(seq) == (12, True)
    sched.update_state_after_alloc(seq)
    assert sched._save_tracker["744"][1] == 12
    sched._lookup_client.hit = 4

    meta = sched.build_connector_meta()

    assert [req for req in meta.requests if req.load_spec is not None] == []
    assert sched._save_tracker["744"][1] == 0


def test_dsv4_a_lookup_that_did_not_answer_reopens_nothing():
    """A timeout or an RPC error is a non-answer: the load is dropped, but the
    tier most likely still holds the prefix, so it is not stored again."""
    sched = _scheduler()
    sched._lookup_client = _LookupClient(hit=12)
    seq = SimpleNamespace(
        id=745,
        num_prompt_tokens=16,
        token_ids=list(range(16)),
        num_cached_tokens=0,
        block_table=[1, 2, 3, 4],
        has_per_req_cache=False,
    )
    assert sched.get_num_new_matched_tokens(seq) == (12, True)
    sched.update_state_after_alloc(seq)
    sched._lookup_client.hit = None

    meta = sched.build_connector_meta()

    assert [req for req in meta.requests if req.load_spec is not None] == []
    assert sched._save_tracker["745"][1] == 12


def test_a_failed_load_leaves_no_remembered_hit_behind():
    """A hit that the transfer could not honour must not be replayed.

    The memo only ever shortcuts the question "how much does the tier hold";
    once a load against that answer has failed, replaying it would re-arm the
    same load without ever asking the tier whether it is still true. (The
    retry suppression that follows a failure is a separate, older gate: it is
    why the next call here answers without reaching the tier at all.)
    """

    sched = _consumer_scheduler(hit=12)
    seq = _consumer_seq(743)

    sched.get_num_new_matched_tokens(seq)
    assert sched._last_tier_hit(seq, "743") == 12

    assert sched.load_failed(743) is True

    assert sched._last_tier_hit(seq, "743") is None
    assert sched.get_num_new_matched_tokens(seq) == (0, False)
    assert sched._lookup_client.calls == ["743"]


def test_lookup_unpin_ids_are_consumed_by_metadata_build():
    sched = _scheduler()
    sched._lookup_in_step = ["lookup-2"]

    meta = sched.build_connector_meta()

    assert meta.requests == []
    assert meta.lookup_requests_in_step == ["lookup-2"]
    assert sched._lookup_in_step == []


def test_engine_core_dispatches_idle_lookup_unpin_metadata():
    meta = LMCacheOffloadMetadata()
    meta.lookup_requests_in_step = ["lookup-3"]
    dispatched = []

    class _Connector:
        is_offload = True

        def build_connector_meta(self):
            return meta

    core = EngineCore.__new__(EngineCore)
    core.kv_transfer_enabled = True
    core.scheduler = SimpleNamespace(
        kv_connector=_Connector(),
        _publish_state_loads=lambda: None,
        _publish_state_stores=lambda: None,
    )
    core.runner_mgr = SimpleNamespace(
        call_func=lambda name, value: dispatched.append((name, value))
    )

    core._dispatch_idle_offload_work()

    assert dispatched == [("process_kvconnector_output", meta)]


def test_chained_prefix_hashes_match_block_manager_with_dcp_hash_size():
    config = MockConfig(
        kv_cache_block_size=4,
        decode_context_parallel_size=2,
        num_kvcache_blocks=20,
    )
    block_manager = BlockManager(config)
    tokens = list(range(32))

    actual = _chained_prefix_hashes(tokens, block_manager.hash_block_size, -1)
    expected = {}
    parent = -1
    for boundary in range(
        block_manager.hash_block_size,
        len(tokens) + 1,
        block_manager.hash_block_size,
    ):
        block_tokens = tokens[boundary - block_manager.hash_block_size : boundary]
        parent = BlockManager.compute_hash(block_tokens, parent)
        expected[boundary] = parent

    assert block_manager.hash_block_size == 8
    assert actual == expected


def test_stateful_page_hit_shrinks_from_16k_to_committed_8k_sidecar():
    sched = _stateful_scheduler(hit=16_384)
    seq = _stateful_seq(req_id=700, num_prompt_tokens=24_576)
    boundary_hash = _commit_sidecar(sched, seq, 8192)

    need, should_park = sched.get_num_new_matched_tokens(seq)

    assert (need, should_park) == (8192, True)
    assert sched._load_specs["700"].lmcache_cached_tokens == 8192
    assert sched._pending_slot_loads["700"] == (8192, boundary_hash)


def test_stateful_page_hit_selects_newest_committed_boundary_not_after_page():
    sched = _stateful_scheduler(hit=20_480)
    # PAGE chunks may advance more frequently than the 8K SLOT cadence.  The
    # composite hit must be the newest committed SLOT boundary covered by the
    # continuous PAGE prefix, not the PAGE frontier itself.
    sched.chunk_size = 256
    seq = _stateful_seq(req_id=743, num_prompt_tokens=32_768)
    _commit_sidecar(sched, seq, 8192)
    newest_hash = _commit_sidecar(sched, seq, 16_384)

    need, should_park = sched.get_num_new_matched_tokens(seq)

    assert (need, should_park) == (16_384, True)
    assert sched._load_specs["743"].lmcache_cached_tokens == 16_384
    assert sched._pending_slot_loads["743"] == (16_384, newest_hash)


def test_stateful_page_hit_ignores_committed_slot_after_page_frontier():
    sched = _stateful_scheduler(hit=12_288)
    sched.chunk_size = 256
    seq = _stateful_seq(req_id=744, num_prompt_tokens=24_576)
    previous_hash = _commit_sidecar(sched, seq, 8192)
    _commit_sidecar(sched, seq, 16_384)

    need, should_park = sched.get_num_new_matched_tokens(seq)

    assert (need, should_park) == (8192, True)
    assert sched._load_specs["744"].lmcache_cached_tokens == 8192
    assert sched._pending_slot_loads["744"] == (8192, previous_hash)


def test_stateful_page_hit_rejects_slot_from_different_prefix_hash():
    sched = _stateful_scheduler(hit=16_384)
    stored = _stateful_seq(req_id=745, num_prompt_tokens=24_576)
    _commit_sidecar(sched, stored, 8192)
    query = _stateful_seq(req_id=746, num_prompt_tokens=24_576)
    query.token_ids = [token + 100_000 for token in query.token_ids]

    result = sched.get_num_new_matched_tokens(query)

    assert result == (0, False)
    assert sched._load_specs == {}
    assert sched._pending_slot_loads == {}
    assert sched._lookup_client.cleared == ["746"]


def test_stateful_page_hit_without_sidecar_is_rejected_and_lookup_cleared():
    sched = _stateful_scheduler(hit=16_384)
    seq = _stateful_seq(req_id=701, num_prompt_tokens=24_576)

    result = sched.get_num_new_matched_tokens(seq)

    assert result == (0, False)
    assert sched._load_specs == {}
    assert sched._pending_slot_loads == {}
    assert sched._lookup_client.cleared == ["701"]


def test_new_scheduler_session_fails_closed_without_rebuilt_slot_index():
    original = _stateful_scheduler(hit=16_384)
    seq = _stateful_seq(req_id=747, num_prompt_tokens=24_576)
    boundary_hash = _commit_sidecar(original, seq, 8192)
    assert boundary_hash in original._committed_sidecar_hashes

    # A new scheduler can rediscover PAGE through LMCache lookup, but the
    # worker-side opaque SLOT objects are not part of that token lookup.  Until
    # a persistent SLOT lookup adapter rebuilds the index, fail closed.
    restarted = _stateful_scheduler(hit=16_384)
    replacement = _stateful_seq(req_id=748, num_prompt_tokens=24_576)

    result = restarted.get_num_new_matched_tokens(replacement)

    assert result == (0, False)
    assert restarted._committed_sidecar_hashes == set()
    assert restarted._pending_slot_loads == {}
    assert restarted._lookup_client.cleared == ["748"]


def test_stateful_lookup_fails_closed_after_commit_index_eviction():
    sched = _stateful_scheduler(hit=16_384)
    sched._committed_sidecar_hashes = connector_module._BoundedLRUSet(1)
    stale = _stateful_seq(req_id=740, num_prompt_tokens=24_576)
    recent = _stateful_seq(req_id=741, num_prompt_tokens=24_576)
    recent.token_ids = [token + 100_000 for token in recent.token_ids]
    stale_hash = _commit_sidecar(sched, stale, 8192)
    recent_hash = _commit_sidecar(sched, recent, 8192)

    result = sched.get_num_new_matched_tokens(stale)

    assert stale_hash not in sched._committed_sidecar_hashes
    assert recent_hash in sched._committed_sidecar_hashes
    assert result == (0, False)
    assert sched._pending_slot_loads == {}
    assert sched._lookup_client.cleared == ["740"]


def test_request_cleanup_retains_recent_global_commit():
    sched = _stateful_scheduler(hit=16_384)
    sched._committed_sidecar_hashes = connector_module._BoundedLRUSet(2)
    seq = _stateful_seq(req_id=742, num_prompt_tokens=24_576)
    boundary_hash = _commit_sidecar(sched, seq, 8192)

    sched.request_finished(seq)

    assert boundary_hash in sched._committed_sidecar_hashes


@pytest.mark.parametrize(
    ("lookup", "num_cached_tokens"),
    [
        (_LookupClient(hit=0), 0),
        (_FailingLookupClient(hit=0), 0),
        (_LookupClient(hit=8192), 8192),
    ],
    ids=["no-hit", "exception", "need-not-positive"],
)
def test_page_lookup_retry_clears_stale_load_state(lookup, num_cached_tokens):
    sched = _stateful_scheduler(hit=0)
    sched._lookup_client = lookup
    seq = SimpleNamespace(
        id=720,
        num_prompt_tokens=16_384,
        token_ids=list(range(16_384)),
        num_cached_tokens=num_cached_tokens,
        block_table=list(range(64)),
        has_per_req_cache=False,
    )
    sched._load_specs["720"] = object()
    sched._pending_slot_loads["720"] = (8192, 123)
    sched._hit_save_floors["720"] = 8192

    result = sched.get_num_new_matched_tokens(seq)

    assert result == (0, False)
    assert "720" not in sched._load_specs
    assert "720" not in sched._pending_slot_loads
    assert "720" not in sched._hit_save_floors
    assert lookup.cleared == ["720"]

    seq.num_cached_tokens = 8192
    sched.update_state_after_alloc(seq)
    save_meta = sched.build_connector_meta()

    assert sched._save_tracker["720"][1] == 8192
    assert len(save_meta.requests) == 1
    assert save_meta.requests[0].save_spec.skip_leading_tokens == 0
    assert save_meta.requests[0].token_ids == seq.token_ids[:8192]


def test_stateless_page_lookup_remains_unchanged():
    sched = _stateful_scheduler(hit=16_384)
    seq = SimpleNamespace(
        id=702,
        num_prompt_tokens=24_576,
        token_ids=list(range(24_576)),
        num_cached_tokens=0,
        has_per_req_cache=False,
    )

    result = sched.get_num_new_matched_tokens(seq)

    assert result == (16_384, True)
    assert sched._load_specs["702"].lmcache_cached_tokens == 16_384
    assert sched._pending_slot_loads == {}


def test_stateful_full_prompt_hit_uses_prior_aligned_sidecar():
    sched = _stateful_scheduler(hit=16_384)
    seq = _stateful_seq(req_id=703, num_prompt_tokens=16_384)
    previous_hash = _commit_sidecar(sched, seq, 8192)
    _commit_sidecar(sched, seq, 16_384)

    need, should_park = sched.get_num_new_matched_tokens(seq)

    assert (need, should_park) == (8192, True)
    assert sched._load_specs["703"].lmcache_cached_tokens == 8192
    assert sched._pending_slot_loads["703"] == (8192, previous_hash)


def test_stateful_load_metadata_includes_slot_destination_group():
    sched = _stateful_scheduler(hit=16_384)
    seq = _stateful_seq(req_id=704, num_prompt_tokens=24_576)
    boundary_hash = _commit_sidecar(sched, seq, 8192)
    sched.get_num_new_matched_tokens(seq)
    seq.state_slot = 3

    sched.update_state_after_alloc(seq)
    assert sched.should_park_for_load_after_alloc(seq) is True
    meta = sched.build_connector_meta()

    assert len(meta.requests) == 1
    request = meta.requests[0]
    assert request.load_spec.lmcache_cached_tokens == 8192
    assert request.slot_load_spec == SlotLoadSpec(
        boundary_tokens=8192,
        boundary_block_hash=boundary_hash,
        destination_group=3,
    )
    assert sched._pending_slot_loads == {}


def test_load_metadata_uses_scheduler_lifetime_generation_on_reused_req_id():
    sched = _stateful_scheduler(hit=16_384)
    operations = []
    for group in (3, 4):
        seq = _stateful_seq(
            req_id=733,
            num_prompt_tokens=24_576,
            group=group,
        )
        seq.offload_loaded = True
        seq.offload_load_failed = True
        _commit_sidecar(sched, seq, 8192)
        sched.get_num_new_matched_tokens(seq)
        sched.update_state_after_alloc(seq)
        request = sched.build_connector_meta().requests[0]
        operations.append(request.load_operation)
        assert seq.offload_loaded is False
        assert seq.offload_load_failed is False
        assert seq._load_operation == request.load_operation
        sched.load_finished(request.load_operation)
        sched.request_finished(seq)

    assert operations == [
        LoadOperationId(733, 0),
        LoadOperationId(733, 1),
    ]


def test_late_load_terminal_cannot_mutate_reused_request_lifecycle():
    sched = _scheduler()
    sched._lookup_client = _LookupClient(hit=12)

    def emit(seq):
        sched.get_num_new_matched_tokens(seq)
        sched.update_state_after_alloc(seq)
        return sched.build_connector_meta().requests[0].load_operation

    old = SimpleNamespace(
        id=737,
        num_prompt_tokens=16,
        token_ids=list(range(16)),
        num_cached_tokens=0,
        block_table=[1, 2, 3, 4],
        has_per_req_cache=False,
    )
    new = SimpleNamespace(
        id=737,
        num_prompt_tokens=16,
        token_ids=list(range(16)),
        num_cached_tokens=0,
        block_table=[5, 6, 7, 8],
        has_per_req_cache=False,
    )
    old_operation = emit(old)
    new_operation = emit(new)

    sched.load_failed(old_operation)

    assert sched._active_load_operations["737"] == (new, new_operation)
    assert sched._load_save_floors["737"] == 0

    sched.load_finished(new_operation)
    assert sched._active_load_operations == {}


def test_save_tracker_resets_when_raw_req_id_gets_new_sequence_lifecycle():
    sched = _scheduler()
    old = _stateful_seq(
        req_id=734,
        num_prompt_tokens=16_384,
        num_cached_tokens=8192,
        group=2,
    )
    new = _stateful_seq(req_id=734, num_prompt_tokens=16_384, group=3)
    sched._save_tracker["734"] = [old, 8192]
    sched._sidecar_hash_cache["734"] = (old, {8192: 1}, [(8192, 1)])
    sched._failed_sidecar_saves["734"] = {(8192, 1)}

    sched.update_state_after_alloc(new)

    assert sched._save_tracker["734"] == [new, 0]
    assert "734" not in sched._sidecar_hash_cache
    assert "734" not in sched._failed_sidecar_saves


def test_stateful_load_rejects_nonzero_post_alloc_hbm_floor():
    sched = _stateful_scheduler(hit=16_384)
    seq = _stateful_seq(req_id=721, num_prompt_tokens=24_576)
    _commit_sidecar(sched, seq, 8192)
    sched.get_num_new_matched_tokens(seq)
    seq.state_slot = 3
    # Faithfully models BlockManager's post-allocation state-copy/prefix hit:
    # a group is assigned and the HBM frontier advances before offload decides.
    seq.num_cached_tokens = 256

    sched.update_state_after_alloc(seq)

    assert sched.should_park_for_load_after_alloc(seq) is False
    assert sched.build_connector_meta().requests == []
    assert sched._pending_slot_loads == {}
    assert sched._load_specs == {}
    assert seq.offload_loaded_tokens == 256
    assert sched._lookup_client.cleared == ["721"]


def test_stateful_load_tracks_identity_until_terminal_callback():
    sched = _stateful_scheduler(hit=16_384)
    seq = _stateful_seq(
        req_id=722,
        num_prompt_tokens=24_576,
        group=3,
    )
    boundary_hash = _commit_sidecar(sched, seq, 8192)
    sched.get_num_new_matched_tokens(seq)
    sched.update_state_after_alloc(seq)
    meta = sched.build_connector_meta()
    load_operation = meta.requests[0].load_operation

    assert sched._active_slot_loads["722"] == (8192, boundary_hash)

    assert sched.load_finished(load_operation) is True
    assert sched.load_finished(load_operation) is False

    assert sched._active_slot_loads == {}
    assert boundary_hash in sched._committed_sidecar_hashes


def test_stateful_load_failure_evicts_committed_boundary_idempotently():
    sched = _stateful_scheduler(hit=16_384)
    seq = _stateful_seq(
        req_id=723,
        num_prompt_tokens=24_576,
        group=3,
    )
    boundary_hash = _commit_sidecar(sched, seq, 8192)
    sched.get_num_new_matched_tokens(seq)
    sched.update_state_after_alloc(seq)
    meta = sched.build_connector_meta()
    load_operation = meta.requests[0].load_operation

    assert sched.load_failed(load_operation) is True
    assert sched.load_failed(load_operation) is False

    assert sched._active_slot_loads == {}
    assert boundary_hash not in sched._committed_sidecar_hashes


def test_stateful_load_failure_falls_back_to_older_committed_boundary():
    sched = _stateful_scheduler(hit=20_480)
    sched.chunk_size = 256
    first = _stateful_seq(
        req_id=749,
        num_prompt_tokens=32_768,
        group=3,
    )
    older_hash = _commit_sidecar(sched, first, 8192)
    failed_hash = _commit_sidecar(sched, first, 16_384)

    sched.get_num_new_matched_tokens(first)
    sched.update_state_after_alloc(first)
    request = sched.build_connector_meta().requests[0]
    assert request.slot_load_spec.boundary_tokens == 16_384

    assert sched.load_failed(request.load_operation) is True
    assert failed_hash not in sched._committed_sidecar_hashes
    assert older_hash in sched._committed_sidecar_hashes

    retry = _stateful_seq(
        req_id=750,
        num_prompt_tokens=32_768,
        group=4,
    )
    need, should_park = sched.get_num_new_matched_tokens(retry)

    assert (need, should_park) == (8192, True)
    assert sched._pending_slot_loads["750"] == (8192, older_hash)


def test_sidecar_hashes_are_computed_once_per_sequence_lifecycle(monkeypatch):
    sched = _stateful_scheduler(hit=16_384)
    seq = _stateful_seq(
        req_id=724,
        num_prompt_tokens=32_768,
        num_cached_tokens=16_384,
        group=3,
    )
    calls = []
    original = _chained_prefix_hashes

    def counted(token_ids, hash_block_size, **kwargs):
        calls.append(len(token_ids) // hash_block_size)
        return original(token_ids, hash_block_size, **kwargs)

    monkeypatch.setattr(
        "atom.kv_transfer.offload.hybrid.dsv4.connector._chained_prefix_hashes",
        counted,
    )

    records = sched._sidecar_boundary_records(seq)
    sched._sidecar_boundary_records(seq)
    sched._next_pending_sidecar_boundary(seq, 0, 32_768)
    sched._sidecar_save_candidate(seq, 16_384)

    assert records
    assert calls == [128]

    replacement = _stateful_seq(
        req_id=724,
        num_prompt_tokens=8192,
        num_cached_tokens=8192,
        group=3,
    )
    sched._sidecar_boundary_records(replacement)
    assert calls == [128, 32]
    sched.request_finished(replacement)
    assert sched._sidecar_hash_cache == {}


def test_stateful_load_without_destination_group_fails_closed():
    sched = _stateful_scheduler(hit=16_384)
    seq = _stateful_seq(req_id=705, num_prompt_tokens=24_576)
    _commit_sidecar(sched, seq, 8192)
    sched.get_num_new_matched_tokens(seq)

    sched.update_state_after_alloc(seq)

    assert sched.should_park_for_load_after_alloc(seq) is False
    assert sched.build_connector_meta().requests == []
    assert sched._pending_slot_loads == {}
    assert sched._lookup_client.cleared == ["705"]


def test_sidecar_save_emits_at_regular_checkpoint_boundary():
    sched = _stateful_scheduler(hit=0)
    sched.sidecar_interval = 16_384
    seq = _stateful_seq(
        req_id=706,
        num_prompt_tokens=24_576,
        num_cached_tokens=16_384,
        group=2,
    )
    sched._save_tracker["706"] = [seq, 0]
    boundary_hash = _chained_prefix_hashes(seq.token_ids, 256, -1)[16_384]

    meta = sched.build_connector_meta()

    assert len(meta.requests) == 1
    request = meta.requests[0]
    assert request.save_spec is not None
    assert request.slot_save_spec == SlotSaveSpec(
        boundary_tokens=16_384,
        boundary_block_hash=boundary_hash,
        source_group=2,
    )
    assert sched._sidecar_save_inflight["706"] == (
        request.save_operation,
        16_384,
        boundary_hash,
    )


def test_slot_save_waits_until_post_allocation_state_copy_forward_completes():
    sched = _stateful_scheduler(hit=0)
    seq = _stateful_seq(
        req_id=732,
        num_prompt_tokens=16_384,
        num_cached_tokens=8192,
        group=5,
    )
    seq._state_initialized_after_alloc = False
    sched._save_tracker["732"] = [seq, 0]
    destination_slot = {"value": "garbage"}
    snapshots = []

    before_forward = sched.build_connector_meta()
    before_request = before_forward.requests[0]
    if before_request.slot_save_spec is not None:
        snapshots.append(destination_slot["value"])

    assert before_request.save_spec is not None
    assert before_request.slot_save_spec is None
    assert snapshots == []

    # StateTransfer.copy initializes the live destination inside forward;
    # postprocess publishes hashes only after that forward has completed.
    destination_slot["value"] = "initialized-from-checkpoint"
    seq._state_initialized_after_alloc = True

    after_forward = sched.build_connector_meta()
    after_request = after_forward.requests[0]
    if after_request.slot_save_spec is not None:
        snapshots.append(destination_slot["value"])

    assert after_request.save_spec is None
    assert after_request.slot_save_spec.boundary_tokens == 8192
    assert after_request.slot_save_spec.source_group == 5
    assert snapshots == ["initialized-from-checkpoint"]


def test_off_interval_terminal_saves_page_without_slot():
    sched = _stateful_scheduler(hit=0)
    sched.sidecar_interval = 16_384
    seq = _stateful_seq(
        req_id=707,
        num_prompt_tokens=24_576,
        num_cached_tokens=24_576,
        group=2,
    )
    sched._save_tracker["707"] = [seq, 16_384]
    regular_hash = _chained_prefix_hashes(seq.token_ids, 256, -1)[16_384]
    sched._committed_sidecar_hashes.add(regular_hash)
    meta = sched.build_connector_meta()

    assert len(meta.requests) == 1
    request = meta.requests[0]
    assert request.save_spec.skip_leading_tokens == 16_384
    assert request.slot_save_spec is None


def test_zero_sidecar_interval_disables_all_slot_saves():
    sched = _stateful_scheduler(hit=0)
    sched.sidecar_interval = 0
    seq = _stateful_seq(
        req_id=714,
        num_prompt_tokens=24_576,
        num_cached_tokens=16_384,
        group=2,
    )
    sched._save_tracker["714"] = [seq, 24_576]

    assert sched.build_connector_meta().requests == []

    seq.num_cached_tokens = 24_576
    assert sched.build_connector_meta().requests == []


def test_sidecar_only_save_emits_when_page_boundary_is_already_stored():
    sched = _stateful_scheduler(hit=0)
    seq = _stateful_seq(
        req_id=708,
        num_prompt_tokens=16_384,
        num_cached_tokens=8192,
        group=2,
    )
    sched._save_tracker["708"] = [seq, 8192]
    boundary_hash = _chained_prefix_hashes(seq.token_ids, 256, -1)[8192]

    meta = sched.build_connector_meta()

    assert len(meta.requests) == 1
    request = meta.requests[0]
    assert request.save_spec is None
    assert request.token_ids == seq.token_ids[:8192]
    assert request.slot_save_spec == SlotSaveSpec(8192, boundary_hash, 2)


def test_page_save_inflight_still_cuts_and_emits_exact_sidecar_boundary():
    sched = _stateful_scheduler(hit=0)
    seq = _stateful_seq(
        req_id=721,
        num_prompt_tokens=16_384,
        num_cached_tokens=4096,
        group=2,
    )
    sched._save_tracker["721"] = [seq, 4096]
    prior_operation = SaveOperationId(seq.id, 0)
    sched._save_nonce = 1
    sched._save_inflight["721"] = {prior_operation}

    assert sched.adjust_prefill_chunk_after_alloc(seq, 8192) == 4096

    seq.num_cached_tokens = 8192
    meta = sched.build_connector_meta()

    assert len(meta.requests) == 1
    request = meta.requests[0]
    assert request.save_spec.skip_leading_tokens == 4096
    assert request.token_ids == seq.token_ids[:8192]
    assert request.slot_save_spec.boundary_tokens == 8192
    assert sched._save_tracker["721"][1] == 8192
    assert sched._save_inflight["721"] == {
        prior_operation,
        request.save_operation,
    }
    assert sched._sidecar_save_inflight["721"][:2] == (
        request.save_operation,
        8192,
    )


def test_save_callbacks_clear_only_matching_operation_generation():
    sched = _stateful_scheduler(hit=0)
    sched.chunk_size = 4096
    sched._save_inflight = {}
    sched._save_nonce = 0
    seq = _stateful_seq(
        req_id=725,
        num_prompt_tokens=16_384,
        num_cached_tokens=4096,
        group=2,
    )
    sched._save_tracker["725"] = [seq, 0]

    page = sched.build_connector_meta().requests[0]
    assert page.save_operation == SaveOperationId(seq.id, 0)

    seq.num_cached_tokens = 8192
    boundary = sched.build_connector_meta().requests[0]
    assert boundary.save_operation == SaveOperationId(seq.id, 1)
    assert sched._save_inflight["725"] == {
        SaveOperationId(seq.id, 0),
        SaveOperationId(seq.id, 1),
    }
    assert sched._sidecar_save_inflight["725"][0] == SaveOperationId(seq.id, 1)

    sched.sidecar_save_finished(page.save_operation)
    assert "725" in sched._sidecar_save_inflight
    assert sched._committed_sidecar_hashes == set()

    sched.save_finished(page.save_operation)
    assert sched._save_inflight["725"] == {SaveOperationId(seq.id, 1)}

    boundary_hash = boundary.slot_save_spec.boundary_block_hash
    sched.sidecar_save_finished(boundary.save_operation)
    assert boundary_hash in sched._committed_sidecar_hashes
    assert "725" not in sched._sidecar_save_inflight

    sched.save_finished(boundary.save_operation)
    assert sched._save_inflight == {}
    assert sched.should_defer_free(seq) is False


def _page_completion(operation, *, succeeded: bool) -> ConnectorCompletion:
    return ConnectorCompletion(DSV4_PAGE_SAVE_CHANNEL, operation, succeeded)


def test_failed_page_save_rolls_the_watermark_back_and_re_emits():
    """A PAGE save that never lands must not leave its range skipped forever.

    The watermark is advanced where the save is *emitted*, so a save dropped on
    admission takes a range of the prefix with it: every later incremental save
    skips it, the PAGE boundary can never become visible, and SLOT publication
    times out for the rest of the sequence's life. The scheduler only learns
    this from the PAGE channel -- `finished_saving` reports the drop and the
    success identically.
    """
    sched = _scheduler()
    seq = SimpleNamespace(
        id=730,
        token_ids=list(range(16)),
        block_table=[1, 2, 3, 4],
        num_prompt_tokens=16,
        num_cached_tokens=8,
        has_per_req_cache=False,
    )
    sched._save_tracker["730"] = [seq, 0]

    first = sched.build_connector_meta().requests[0]
    assert first.save_spec.skip_leading_tokens == 0
    assert sched._save_tracker["730"][1] == 8

    # The worker dropped it (max_pending_saves). Nothing was persisted.
    assert (
        sched.connector_completion(
            _page_completion(first.save_operation, succeeded=False)
        )
        is True
    )
    assert sched._save_tracker["730"][1] == 0
    # Failure must not be counted as saved bytes.
    assert sched.total_saved_tokens == 0

    # `save_finished` still arrives, and clears the operation so the next step
    # is free to re-emit the range the drop left behind.
    sched.save_finished(first.save_operation)
    assert sched._save_inflight == {}
    assert sched.total_saved_tokens == 0

    retry = sched.build_connector_meta().requests[0]
    assert retry.save_operation != first.save_operation
    assert retry.save_spec.skip_leading_tokens == 0
    assert retry.token_ids == list(range(8))

    # This one lands: the advance stands and the record is retired.
    assert (
        sched.connector_completion(
            _page_completion(retry.save_operation, succeeded=True)
        )
        is True
    )
    assert sched._save_tracker["730"][1] == 8
    assert sched._save_watermark_rollback == {}

    sched.save_finished(retry.save_operation)
    assert sched.total_saved_tokens == 8

    seq.num_cached_tokens = 16
    tail = sched.build_connector_meta().requests[0]
    assert tail.save_spec.skip_leading_tokens == 8


@pytest.mark.parametrize("late_completion", [False, True])
def test_failed_page_retries_end_without_reclaiming_a_live_copy(
    monkeypatch, seq_factory, late_completion
):
    import time

    now = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    offload = _scheduler()
    monkeypatch.setattr(offload, "save_abandon_timeout_s", lambda: 30.0)
    engine = Scheduler(MockConfig())
    seq = seq_factory(list(range(16)), sampling_params=SamplingParams(max_tokens=1))
    engine.add(seq)
    batch, _ = engine.schedule()
    engine.kv_connector = offload
    sid = str(seq.id)
    offload._save_tracker[sid] = [seq, 0]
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

    def fail(operation):
        engine._update_from_kv_xfer_finished(
            KVConnectorOutput(
                finished_saving={operation},
                connector_completions={_page_completion(operation, succeeded=False)},
            )
        )

    for elapsed in (1, 10, 20, 29):
        now[0] = 1000.0 + elapsed
        operation = offload.build_connector_meta().requests[0].save_operation
        if elapsed != 29 or not late_completion:
            fail(operation)
        assert seq.block_table

    now[0] = 1031.0
    assert (
        not offload.build_connector_meta().requests
    ), "retries must stop without progress"
    # The most recent copy still has its full retention window.
    assert engine._reconcile_stalled_deferred_saves() == 0
    assert seq.block_table
    if late_completion:
        assert offload.should_defer_free(seq)
        fail(operation)
    else:
        # A quiet idle poll eventually reclaims the undispatched retry too.
        now[0] = 1060.0
        assert engine._reconcile_stalled_deferred_saves() == 1

    assert not seq.block_table
    assert not offload._save_tracker
    assert not offload._finished_save_progress_at
    assert not offload.has_pending_work()
    assert engine.is_finished()


def test_successful_page_save_refreshes_finished_request_progress(monkeypatch):
    import time

    now = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    sched = _scheduler()
    monkeypatch.setattr(sched, "save_abandon_timeout_s", lambda: 30.0)
    seq = SimpleNamespace(
        id=732,
        token_ids=list(range(16)),
        block_table=[1, 2, 3, 4],
        num_prompt_tokens=16,
        num_cached_tokens=8,
    )
    sched._save_tracker["732"] = [seq, 0]
    first = sched.build_connector_meta().requests[0]
    seq.num_cached_tokens = 16
    sched.request_finished(seq)
    now[0] = 1029.0
    sched.process_completions(
        KVConnectorOutput(
            finished_saving={first.save_operation},
            connector_completions={
                _page_completion(first.save_operation, succeeded=True)
            },
        )
    )

    now[0] = 1031.0
    suffix = sched.build_connector_meta().requests[0]
    assert suffix.save_spec.skip_leading_tokens == 8
    sched.process_completions(
        KVConnectorOutput(
            finished_saving={suffix.save_operation},
            connector_completions={
                _page_completion(suffix.save_operation, succeeded=True)
            },
        )
    )
    assert not sched.should_defer_free(seq)
    sched.source_blocks_released(seq)
    assert not sched._finished_save_progress_at


def test_retry_expiry_keeps_inflight_sidecar_owned(monkeypatch):
    import time

    now = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    sched = _stateful_scheduler(hit=0)
    monkeypatch.setattr(sched, "save_abandon_timeout_s", lambda: 30.0)
    seq = _stateful_seq(
        req_id=733, num_prompt_tokens=8192, num_cached_tokens=8192, group=2
    )
    sched._save_tracker["733"] = [seq, 0]
    req = sched.build_connector_meta().requests[0]
    sched.request_finished(seq)
    now[0] = 1031.0
    sched.process_completions(
        KVConnectorOutput(
            finished_saving={req.save_operation},
            connector_completions={
                _page_completion(req.save_operation, succeeded=False)
            },
        )
    )
    assert sched.should_defer_free(seq), "the sidecar still reads source blocks"
    assert not sched.build_connector_meta().requests
    sched.sidecar_save_failed(req.save_operation)
    assert not sched.should_defer_free(seq)


def test_page_watermark_records_do_not_outlive_their_request():
    """Records are keyed by operation, so they must be dropped with the request."""
    sched = _scheduler()
    seq = SimpleNamespace(
        id=731,
        token_ids=list(range(16)),
        block_table=[1, 2, 3, 4],
        num_prompt_tokens=16,
        num_cached_tokens=8,
        has_per_req_cache=False,
    )
    sched._save_tracker["731"] = [seq, 0]
    sched.build_connector_meta()
    assert sched._save_watermark_rollback["731"]

    sched.abandon_save(seq.id)
    assert sched._save_watermark_rollback == {}

    sched._save_tracker["731"] = [seq, 0]
    sched.build_connector_meta()
    assert sched._save_watermark_rollback["731"]

    sched._save_inflight.clear()
    sched.request_finished(seq)
    assert sched._save_watermark_rollback == {}


def test_a_deferred_request_is_forgotten_when_its_blocks_come_back():
    """`request_finished` cannot be the terminal for a request that defers.

    It runs while `should_defer_free` is still True -- the save is the reason
    the blocks are held -- so the tracker, which holds the `Sequence` and is
    what the save loop iterates, has to survive it. `save_finished` clears only
    `_save_inflight`, and `abandon_save` / `release_stalled_save` are failure
    exits, so nothing else ever drops it: the scheduler saying the blocks are
    back is the only remaining terminal. Miss it and every completed request
    leaks its tracker entry, and one whose watermark was rolled back keeps
    re-emitting saves against a freed, reusable block table.
    """
    sched = _scheduler()
    seq = SimpleNamespace(
        id=740,
        token_ids=list(range(16)),
        block_table=[1, 2, 3, 4],
        num_prompt_tokens=16,
        num_cached_tokens=8,
        has_per_req_cache=False,
    )
    sched._save_tracker["740"] = [seq, 0]
    sched._failed_sidecar_saves["740"] = {(8, 0xABC)}
    sched.build_connector_meta()
    assert sched._save_inflight["740"] and sched._save_watermark_rollback["740"]

    sched.request_finished(seq)
    assert sched.should_defer_free(seq) is True
    assert sched._save_tracker["740"][0] is seq, "the save still reads these blocks"

    # The save reports; nothing is deferring the free any more.
    sched._save_inflight.clear()
    assert sched.should_defer_free(seq) is False
    assert "740" in sched._save_tracker, "completion alone does not retire it"

    sched.source_blocks_released(seq)

    assert sched._save_tracker == {}
    assert sched._failed_sidecar_saves == {}
    assert sched._save_watermark_rollback == {}


def test_a_released_request_does_not_take_a_successors_tracker_entry():
    """Identity-guarded, like every other terminal here.

    A recycled request id whose new lifecycle has already registered must not
    lose its entry to the previous one's release.
    """
    sched = _scheduler()
    old = SimpleNamespace(id=741)
    new = SimpleNamespace(id=741)
    sched._save_tracker["741"] = [new, 0]

    sched.source_blocks_released(old)

    assert sched._save_tracker["741"][0] is new


def test_worker_reports_a_page_verdict_on_every_terminal_path():
    """A missing report strands the operation in the TP aggregator forever."""
    conn = LMCacheOffloadConnector.__new__(LMCacheOffloadConnector)
    conn._lock = threading.Lock()
    conn._done_save = set()
    conn._done_page_save = set()
    conn._failed_page_save = set()
    conn._done_sidecar_save = set()
    conn._failed_sidecar_save = set()
    conn._pending_save_ops = {}
    conn._pending_legacy_save_ops = {}
    conn._max_pending_saves = 4

    operation = SaveOperationId(732, 0)
    req = SimpleNamespace(
        req_id=732,
        token_ids=list(range(8)),
        block_ids=[1, 2],
        save_spec=SimpleNamespace(skip_leading_tokens=0, can_save=True),
        slot_save_spec=None,
        save_operation=operation,
    )

    conn._finish_unadmitted_save(req)

    assert conn._failed_page_save == {operation}
    assert conn._done_page_save == set()
    # It is still reported as terminal on the plain saving path, so the
    # scheduler's inflight bookkeeping still clears.
    assert conn._done_save == {operation}

    # A SLOT-only save moved no watermark and must not claim a PAGE verdict.
    conn._failed_page_save.clear()
    conn._done_save.clear()
    slot_only = SimpleNamespace(
        req_id=733,
        token_ids=list(range(8)),
        block_ids=[1, 2],
        save_spec=None,
        slot_save_spec=SimpleNamespace(boundary_tokens=8, boundary_block_hash=7),
        save_operation=SaveOperationId(733, 0),
    )
    conn._finish_unadmitted_save(slot_only)
    assert conn._failed_page_save == set()
    assert conn._done_page_save == set()


def test_raw_callbacks_cannot_retire_exact_active_operations():
    page_sched = _scheduler()
    page_seq = SimpleNamespace(
        id=728,
        token_ids=list(range(8)),
        block_table=[1, 2],
        num_prompt_tokens=8,
        num_cached_tokens=8,
        has_per_req_cache=False,
    )
    page_sched._save_tracker["728"] = [page_seq, 0]
    page_request = page_sched.build_connector_meta().requests[0]

    page_sched.save_finished(page_seq.id)

    assert page_sched._save_inflight["728"] == {page_request.save_operation}

    stateful_sched = _stateful_scheduler(hit=0)
    stateful_seq = _stateful_seq(
        req_id=729,
        num_prompt_tokens=8192,
        num_cached_tokens=8192,
        group=2,
    )
    stateful_sched._save_tracker["729"] = [stateful_seq, 8192]
    sidecar_request = stateful_sched.build_connector_meta().requests[0]
    boundary_hash = sidecar_request.slot_save_spec.boundary_block_hash

    stateful_sched.sidecar_save_finished(stateful_seq.id)
    stateful_sched.sidecar_save_failed(stateful_seq.id)

    assert stateful_sched._sidecar_save_inflight["729"][0] == (
        sidecar_request.save_operation
    )
    assert boundary_hash not in stateful_sched._committed_sidecar_hashes
    assert stateful_sched._failed_sidecar_saves == {}

    load_operation = LoadOperationId(stateful_seq.id, 99)
    stateful_sched._active_load_operations["729"] = (
        stateful_seq,
        load_operation,
    )
    stateful_sched._active_slot_loads["729"] = (8192, boundary_hash)
    stateful_sched._committed_sidecar_hashes.add(boundary_hash)

    assert stateful_sched.load_finished(stateful_seq.id) is False
    assert stateful_sched.load_failed(stateful_seq.id) is False
    assert stateful_sched._active_load_operations["729"] == (
        stateful_seq,
        load_operation,
    )
    assert stateful_sched._active_slot_loads["729"] == (8192, boundary_hash)
    assert boundary_hash in stateful_sched._committed_sidecar_hashes


def test_raw_callbacks_remain_compatible_with_legacy_operations():
    sched = _scheduler()
    seq = SimpleNamespace(
        id=730,
        num_prompt_tokens=8,
        num_cached_tokens=8,
    )
    sid = str(seq.id)

    sched._save_inflight[sid] = {seq.id}
    sched.save_finished(seq.id)
    assert sid not in sched._save_inflight

    sched._sidecar_save_inflight[sid] = (seq.id, 8, 123)
    sched.sidecar_save_finished(seq.id)
    assert sid not in sched._sidecar_save_inflight
    assert 123 in sched._committed_sidecar_hashes

    sched._sidecar_save_inflight[sid] = (seq.id, 8, 456)
    sched.sidecar_save_failed(seq.id)
    assert sid not in sched._sidecar_save_inflight
    assert sched._failed_sidecar_saves[sid] == {(8, 456)}

    sched._active_slot_loads[sid] = (8, 123)
    sched._load_save_floors[sid] = 4
    sched._save_tracker[sid] = [seq, 8]
    assert sched.load_failed(seq.id) is True
    assert sid not in sched._active_slot_loads
    assert 123 not in sched._committed_sidecar_hashes
    assert sched._save_tracker[sid][1] == 4

    sched._active_slot_loads[sid] = (8, 456)
    sched._load_save_floors[sid] = 4
    assert sched.load_finished(seq.id) is True
    assert sid not in sched._active_slot_loads
    assert sid not in sched._load_save_floors


def test_save_nonce_is_never_reused_after_request_id_cleanup():
    sched = _stateful_scheduler(hit=0)
    first_seq = _stateful_seq(req_id=727, num_prompt_tokens=8192, group=2)
    first = sched._next_save_operation(first_seq)

    sched.request_finished(first_seq)

    reused_seq = _stateful_seq(req_id=727, num_prompt_tokens=8192, group=2)
    second = sched._next_save_operation(reused_seq)
    sched._save_inflight["727"] = {second}
    sched.save_finished(first)

    assert first.req_id == second.req_id
    assert second.generation > first.generation
    assert sched._save_inflight["727"] == {second}


def test_tp_cross_generation_reports_do_not_clear_or_commit_until_matched():
    sched = _stateful_scheduler(hit=0)
    sched.chunk_size = 4096
    seq = _stateful_seq(
        req_id=726,
        num_prompt_tokens=16_384,
        num_cached_tokens=4096,
        group=2,
    )
    sched._save_tracker["726"] = [seq, 0]
    page = sched.build_connector_meta().requests[0]
    seq.num_cached_tokens = 8192
    boundary = sched.build_connector_meta().requests[0]
    boundary_hash = boundary.slot_save_spec.boundary_block_hash
    aggregator = KVOutputAggregator(world_size=2)
    host = Scheduler.__new__(Scheduler)
    host._early_load = EarlyLoadState()
    host.kv_connector = sched
    host.deferred_free_blocks = {}
    host.finished_recving_kv_req_ids = []
    host.failed_recving_kv_req_ids = []

    mixed = aggregator.aggregate(
        [
            KVConnectorOutput(finished_saving={page.save_operation}),
            KVConnectorOutput(
                finished_saving={boundary.save_operation},
                connector_completions={
                    ConnectorCompletion(
                        DSV4_CHECKPOINT_SAVE_CHANNEL,
                        boundary.save_operation,
                        True,
                    )
                },
            ),
        ]
    )
    host._update_from_kv_xfer_finished(mixed)

    assert sched._save_inflight["726"] == {
        page.save_operation,
        boundary.save_operation,
    }
    assert boundary_hash not in sched._committed_sidecar_hashes

    matched = aggregator.aggregate(
        [
            KVConnectorOutput(
                finished_saving={boundary.save_operation},
                connector_completions={
                    ConnectorCompletion(
                        DSV4_CHECKPOINT_SAVE_CHANNEL,
                        boundary.save_operation,
                        True,
                    )
                },
            ),
            KVConnectorOutput(finished_saving={page.save_operation}),
        ]
    )
    host._update_from_kv_xfer_finished(matched)

    assert sched._save_inflight == {}
    assert sched._sidecar_save_inflight == {}
    assert boundary_hash in sched._committed_sidecar_hashes
    assert aggregator.pending_count == (0, 0)


def test_earlier_save_completion_clears_only_its_page_generation():
    sched = _stateful_scheduler(hit=0)
    seq = _stateful_seq(
        req_id=722,
        num_prompt_tokens=16_384,
        num_cached_tokens=8192,
        group=2,
    )
    sched._save_tracker["722"] = [seq, 4096]
    prior_operation = SaveOperationId(seq.id, 0)
    sched._save_nonce = 1
    sched._save_inflight["722"] = {prior_operation}
    meta = sched.build_connector_meta()
    assert meta.requests[0].save_spec.skip_leading_tokens == 4096
    boundary_operation = meta.requests[0].save_operation

    sched.save_finished(prior_operation)

    assert sched._save_inflight["722"] == {boundary_operation}
    assert "722" in sched._sidecar_save_inflight

    sched.sidecar_save_finished(boundary_operation)
    assert sched._save_inflight["722"] == {boundary_operation}

    sched.save_finished(boundary_operation)
    assert "722" not in sched._save_inflight
    assert "722" not in sched._sidecar_save_inflight


def test_collapsed_sidecar_and_save_completion_clears_page_inflight():
    sched = _stateful_scheduler(hit=0)
    seq = _stateful_seq(
        req_id=723,
        num_prompt_tokens=16_384,
        num_cached_tokens=8192,
        group=2,
    )
    sched._save_tracker["723"] = [seq, 4096]
    prior_operation = SaveOperationId(seq.id, 0)
    sched._save_nonce = 1
    sched._save_inflight["723"] = {prior_operation}
    boundary_operation = sched.build_connector_meta().requests[0].save_operation
    host = Scheduler.__new__(Scheduler)
    host._early_load = EarlyLoadState()
    host.kv_connector = sched
    host.deferred_free_blocks = {}
    host.finished_recving_kv_req_ids = []
    host.failed_recving_kv_req_ids = []

    host._update_from_kv_xfer_finished(
        KVConnectorOutput(
            finished_saving={prior_operation, boundary_operation},
            connector_completions={
                ConnectorCompletion(
                    DSV4_CHECKPOINT_SAVE_CHANNEL,
                    boundary_operation,
                    True,
                )
            },
        )
    )

    assert "723" not in sched._save_inflight
    assert "723" not in sched._sidecar_save_inflight


@pytest.mark.parametrize(
    ("field", "callback"),
    [
        ("finished_loading", "load_finished"),
        ("failed_loading", "load_failed"),
    ],
)
def test_offload_completion_processing_calls_load_terminal_once(field, callback):
    calls = []

    class _Connector(_OffloadMixinStub):
        is_producer = False
        is_offload = True

        def load_finished(self, req_id):
            calls.append(("load_finished", req_id))

        def load_failed(self, req_id):
            calls.append(("load_failed", req_id))

    output = _Connector().process_completions(KVConnectorOutput(**{field: {725}}))

    assert calls == [(callback, 725)]
    assert getattr(output, field) == {725}


@pytest.mark.parametrize(
    ("field", "terminal_callback"),
    [
        ("finished_loading", "load_finished"),
        ("failed_loading", "load_failed"),
    ],
)
def test_aborted_parked_load_defers_owned_resources_until_terminal(
    field,
    terminal_callback,
):
    events = []
    seq = SimpleNamespace(
        id=729,
        status=SequenceStatus.ABORTED,
        offload_loaded=False,
        offload_load_failed=False,
        block_table=[10, 11],
        has_per_req_cache=True,
        state_slot=3,
        _counted_as_inflight_load=True,
    )

    class _Connector(_OffloadMixinStub):
        is_producer = False
        is_offload = True

        def load_finished(self, req_id):
            events.append(("load_finished", req_id))

        def load_failed(self, req_id):
            events.append(("load_failed", req_id))

        def request_finished(self, value):
            events.append(("request_finished", value.id))

    def deallocate(value):
        events.append(("deallocate", value.id))
        value.block_table.clear()
        value.state_slot = -1

    host = Scheduler.__new__(Scheduler)

    host._early_load = EarlyLoadState()
    host._inflight_prefix_wait = {}
    host.kv_connector = _Connector()
    host.block_manager = SimpleNamespace(deallocate=deallocate)
    host.deferred_free_blocks = {}
    host.finished_recving_kv_req_ids = []
    host.failed_recving_kv_req_ids = []
    host._num_parked_remote_kv = 1
    host._rejected = []

    host._finish_rejected_waiting(seq)

    assert host._rejected == [seq]
    assert host.deferred_free_blocks[seq.id] is seq
    assert seq._awaiting_aborted_load_cleanup is True
    assert seq.block_table == [10, 11]
    assert seq.state_slot == 3
    assert host._num_parked_remote_kv == 1

    host._update_from_kv_xfer_finished(KVConnectorOutput(**{field: {seq.id}}))

    assert events == [
        (terminal_callback, seq.id),
        ("request_finished", seq.id),
        ("deallocate", seq.id),
    ]
    assert host.deferred_free_blocks == {}
    assert host._num_parked_remote_kv == 0
    assert seq.block_table == []
    assert seq.state_slot == -1
    assert host.finished_recving_kv_req_ids == []
    assert host.failed_recving_kv_req_ids == []


@pytest.mark.parametrize(
    "queued_field",
    ["finished_recving_kv_req_ids", "failed_recving_kv_req_ids"],
)
def test_aborted_parked_load_consumes_already_queued_terminal(queued_field):
    events = []
    seq = SimpleNamespace(
        id=731,
        status=SequenceStatus.ABORTED,
        offload_loaded=False,
        offload_load_failed=False,
        block_table=[12, 13],
        has_per_req_cache=True,
        state_slot=4,
        _counted_as_inflight_load=True,
    )

    class _Connector(_OffloadMixinStub):
        is_producer = False
        is_offload = True

        def load_finished(self, req_id):
            events.append(("unexpected_load_finished", req_id))

        def load_failed(self, req_id):
            events.append(("unexpected_load_failed", req_id))

        def request_finished(self, value):
            events.append(("request_finished", value.id))

    def deallocate(value):
        events.append(("deallocate", value.id))
        value.block_table.clear()
        value.state_slot = -1

    host = Scheduler.__new__(Scheduler)

    host._early_load = EarlyLoadState()
    host._inflight_prefix_wait = {}
    host.kv_connector = _Connector()
    host.block_manager = SimpleNamespace(deallocate=deallocate)
    host.deferred_free_blocks = {}
    host.finished_recving_kv_req_ids = []
    host.failed_recving_kv_req_ids = []
    getattr(host, queued_field).append(seq.id)
    host._num_parked_remote_kv = 1
    host._rejected = []

    host._finish_rejected_waiting(seq)

    assert events == [
        ("request_finished", seq.id),
        ("deallocate", seq.id),
    ]
    assert host._rejected == [seq]
    assert host.deferred_free_blocks == {}
    assert host.finished_recving_kv_req_ids == []
    assert host.failed_recving_kv_req_ids == []
    assert host._num_parked_remote_kv == 0
    assert seq.block_table == []
    assert seq.state_slot == -1
    assert not hasattr(seq, "_awaiting_aborted_load_cleanup")


@pytest.mark.parametrize(
    ("terminal_field", "terminal_callback", "consumed_flag"),
    [
        ("finished_loading", "load_finished", "offload_loaded"),
        ("failed_loading", "load_failed", "offload_load_failed"),
    ],
)
def test_abort_cleans_load_whose_terminal_was_already_consumed(
    terminal_field,
    terminal_callback,
    consumed_flag,
):
    events = []
    seq = SimpleNamespace(
        id=738,
        status=SequenceStatus.WAITING_FOR_REMOTE_KVS,
        block_table=[14, 15],
        has_per_req_cache=True,
        state_slot=5,
        _counted_as_inflight_load=True,
        num_cached_tokens=4,
        num_tokens=8,
        offload_loaded_tokens=4,
        offload_load_start_tokens=4,
        offload_joint=OffloadJointRecord(),
    )

    class _Connector(_OffloadMixinStub):
        is_producer = False
        is_offload = True

        def load_finished(self, req_id):
            events.append(("load_finished", req_id))
            return True

        def load_failed(self, req_id):
            events.append(("load_failed", req_id))
            return True

        def request_finished(self, value):
            events.append(("request_finished", value.id))

    def deallocate(value):
        events.append(("deallocate", value.id))
        value.block_table.clear()
        value.state_slot = -1

    host = Scheduler.__new__(Scheduler)

    host._early_load = EarlyLoadState()
    host._inflight_prefix_wait = {}
    host.kv_connector = _Connector()
    host.block_manager = SimpleNamespace(
        kv_events_enabled=False,
        deallocate=deallocate,
    )
    host.deferred_free_blocks = {}
    host.finished_recving_kv_req_ids = []
    host.failed_recving_kv_req_ids = []
    host._num_parked_remote_kv = 1
    host._rejected = []

    host._update_from_kv_xfer_finished(KVConnectorOutput(**{terminal_field: {seq.id}}))
    host._resolve_offload_load(seq)
    assert getattr(seq, consumed_flag) is True
    assert host.finished_recving_kv_req_ids == []
    assert host.failed_recving_kv_req_ids == []

    seq.status = SequenceStatus.ABORTED
    host._finish_rejected_waiting(seq)

    assert events == [
        (terminal_callback, seq.id),
        ("request_finished", seq.id),
        ("deallocate", seq.id),
    ]
    assert host.deferred_free_blocks == {}
    assert host._num_parked_remote_kv == 0
    assert seq.block_table == []
    assert seq.state_slot == -1
    assert not hasattr(seq, "_awaiting_aborted_load_cleanup")


def test_consume_failed_remote_kv_does_not_repeat_terminal_callback():
    calls = []
    seq = SimpleNamespace(
        id=730,
        status=SequenceStatus.WAITING_FOR_REMOTE_KVS,
        block_table=[1],
        num_cached_tokens=4,
        offload_joint=OffloadJointRecord(),
    )

    class _Connector:
        is_producer = False
        is_offload = True

        def load_failed(self, req_id):
            calls.append(req_id)

    host = Scheduler.__new__(Scheduler)

    host._early_load = EarlyLoadState()
    host.kv_connector = _Connector()
    host.failed_recving_kv_req_ids = [seq.id]
    host._num_parked_remote_kv = 0

    assert host._consume_failed_remote_kv(seq) is True
    assert calls == []


def test_sidecar_save_waits_for_exact_completed_boundary():
    sched = _stateful_scheduler(hit=0)
    seq = _stateful_seq(
        req_id=709,
        num_prompt_tokens=16_384,
        num_cached_tokens=8191,
        group=2,
    )
    sched._save_tracker["709"] = [seq, 8192]

    assert sched.build_connector_meta().requests == []

    seq.num_cached_tokens = 8192
    meta = sched.build_connector_meta()

    assert len(meta.requests) == 1
    assert meta.requests[0].slot_save_spec.boundary_tokens == 8192


def test_sidecar_save_is_not_duplicated_while_inflight_or_after_commit():
    sched = _stateful_scheduler(hit=0)
    seq = _stateful_seq(
        req_id=710,
        num_prompt_tokens=16_384,
        num_cached_tokens=8192,
        group=2,
    )
    sched._save_tracker["710"] = [seq, 8192]

    first = sched.build_connector_meta()
    save_operation = first.requests[0].save_operation
    boundary_hash = first.requests[0].slot_save_spec.boundary_block_hash
    assert sched.build_connector_meta().requests == []

    sched.save_finished(save_operation)
    assert sched.build_connector_meta().requests == []

    sched.sidecar_save_finished(save_operation)
    assert boundary_hash in sched._committed_sidecar_hashes
    assert sched.build_connector_meta().requests == []


def test_terminal_sidecar_is_emitted_after_earlier_inflight_boundary_completes():
    sched = _stateful_scheduler(hit=0)
    seq = _stateful_seq(
        req_id=720,
        num_prompt_tokens=16_384,
        num_cached_tokens=8192,
        group=2,
    )
    sched._save_tracker["720"] = [seq, 8192]

    first = sched.build_connector_meta()
    first_operation = first.requests[0].save_operation
    assert first.requests[0].slot_save_spec.boundary_tokens == 8192

    # The request reaches its terminal boundary while B1 is still publishing.
    seq.num_cached_tokens = 16_384
    sched.request_finished(seq)
    assert sched.should_defer_free(seq) is True
    page_only = sched.build_connector_meta()
    assert len(page_only.requests) == 1
    assert page_only.requests[0].slot_save_spec is None
    sched.save_finished(page_only.requests[0].save_operation)

    sched.sidecar_save_finished(first_operation)
    assert sched.should_defer_free(seq) is True

    terminal = sched.build_connector_meta()
    assert len(terminal.requests) == 1
    assert terminal.requests[0].slot_save_spec.boundary_tokens == 16_384


def test_sidecar_save_failure_clears_inflight_without_committing():
    sched = _stateful_scheduler(hit=0)
    seq = _stateful_seq(
        req_id=715,
        num_prompt_tokens=16_384,
        num_cached_tokens=8192,
        group=2,
    )
    sched._save_tracker["715"] = [seq, 8192]
    meta = sched.build_connector_meta()
    save_operation = meta.requests[0].save_operation
    boundary_hash = meta.requests[0].slot_save_spec.boundary_block_hash

    sched.sidecar_save_failed(save_operation)

    assert "715" not in sched._sidecar_save_inflight
    assert boundary_hash not in sched._committed_sidecar_hashes


def test_failed_terminal_sidecar_does_not_pin_or_retry_finished_request():
    sched = _stateful_scheduler(hit=0)
    seq = _stateful_seq(
        req_id=719,
        num_prompt_tokens=8192,
        num_cached_tokens=8192,
        group=2,
    )
    sched._save_tracker["719"] = [seq, 8192]
    meta = sched.build_connector_meta()
    save_operation = meta.requests[0].save_operation
    boundary_hash = meta.requests[0].slot_save_spec.boundary_block_hash

    sched.request_finished(seq)
    sched.sidecar_save_failed(save_operation)
    sched.save_finished(save_operation)

    assert boundary_hash not in sched._committed_sidecar_hashes
    assert sched.should_defer_free(seq) is False
    sched.request_finished(seq)
    assert "719" not in sched._save_tracker
    assert sched.build_connector_meta().requests == []


def test_tp_partial_sidecar_completion_never_commits():
    sched = _stateful_scheduler(hit=0)
    seq = _stateful_seq(
        req_id=716,
        num_prompt_tokens=16_384,
        num_cached_tokens=8192,
        group=2,
    )
    sched._save_tracker["716"] = [seq, 8192]
    meta = sched.build_connector_meta()
    save_operation = meta.requests[0].save_operation
    boundary_hash = meta.requests[0].slot_save_spec.boundary_block_hash
    host = Scheduler.__new__(Scheduler)
    host._early_load = EarlyLoadState()
    host.kv_connector = sched
    host.deferred_free_blocks = {}
    aggregator = KVOutputAggregator(world_size=2)

    partial = aggregator.aggregate(
        [
            KVConnectorOutput(
                connector_completions={
                    ConnectorCompletion(
                        DSV4_CHECKPOINT_SAVE_CHANNEL,
                        save_operation,
                        True,
                    )
                }
            ),
            KVConnectorOutput(),
        ]
    )
    host._update_from_kv_xfer_finished(partial)

    assert boundary_hash not in sched._committed_sidecar_hashes
    assert sched._sidecar_save_inflight["716"] == (
        save_operation,
        8192,
        boundary_hash,
    )

    terminal = aggregator.aggregate(
        [
            KVConnectorOutput(),
            KVConnectorOutput(
                connector_completions={
                    ConnectorCompletion(
                        DSV4_CHECKPOINT_SAVE_CHANNEL,
                        save_operation,
                        True,
                    )
                }
            ),
        ]
    )
    host._update_from_kv_xfer_finished(terminal)

    assert boundary_hash in sched._committed_sidecar_hashes
    assert "716" not in sched._sidecar_save_inflight


def test_tp_sidecar_failure_prevents_commit_after_all_workers_terminal():
    sched = _stateful_scheduler(hit=0)
    seq = _stateful_seq(
        req_id=751,
        num_prompt_tokens=16_384,
        num_cached_tokens=8192,
        group=2,
    )
    sched._save_tracker["751"] = [seq, 8192]
    meta = sched.build_connector_meta()
    save_operation = meta.requests[0].save_operation
    boundary_hash = meta.requests[0].slot_save_spec.boundary_block_hash
    host = Scheduler.__new__(Scheduler)
    host._early_load = EarlyLoadState()
    host.kv_connector = sched
    host.deferred_free_blocks = {}
    aggregator = KVOutputAggregator(world_size=2)

    partial = aggregator.aggregate(
        [
            KVConnectorOutput(
                connector_completions={
                    ConnectorCompletion(
                        DSV4_CHECKPOINT_SAVE_CHANNEL,
                        save_operation,
                        True,
                    )
                }
            ),
            KVConnectorOutput(),
        ]
    )
    host._update_from_kv_xfer_finished(partial)
    assert boundary_hash not in sched._committed_sidecar_hashes

    terminal = aggregator.aggregate(
        [
            KVConnectorOutput(),
            KVConnectorOutput(
                connector_completions={
                    ConnectorCompletion(
                        DSV4_CHECKPOINT_SAVE_CHANNEL,
                        save_operation,
                        False,
                    )
                }
            ),
        ]
    )
    host._update_from_kv_xfer_finished(terminal)

    assert boundary_hash not in sched._committed_sidecar_hashes
    assert "751" not in sched._sidecar_save_inflight
    assert sched._failed_sidecar_saves["751"] == {(8192, boundary_hash)}


def test_request_finish_retains_tracker_for_pending_and_inflight_sidecar():
    sched = _stateful_scheduler(hit=0)
    seq = _stateful_seq(
        req_id=717,
        num_prompt_tokens=8192,
        num_cached_tokens=8192,
        group=2,
    )
    sched._save_tracker["717"] = [seq, 8192]

    sched.request_finished(seq)
    assert "717" in sched._save_tracker
    assert sched.should_defer_free(seq) is True

    meta = sched.build_connector_meta()
    save_operation = meta.requests[0].save_operation
    boundary_hash = meta.requests[0].slot_save_spec.boundary_block_hash
    assert "717" not in sched._save_inflight
    sched.request_finished(seq)
    assert "717" in sched._save_tracker
    assert sched.should_defer_free(seq) is True

    sched.sidecar_save_finished(save_operation)
    assert boundary_hash in sched._committed_sidecar_hashes
    assert sched.should_defer_free(seq) is False

    sched.save_finished(save_operation)
    sched.request_finished(seq)
    assert sched.should_defer_free(seq) is False
    assert "717" not in sched._save_tracker


def test_request_finish_retains_tracker_for_pending_page_save():
    sched = _scheduler()
    seq = SimpleNamespace(
        id=718,
        token_ids=list(range(8)),
        block_table=[3, 4],
        num_prompt_tokens=8,
        num_cached_tokens=8,
        has_per_req_cache=False,
    )
    sched._save_tracker["718"] = [seq, 0]

    sched.request_finished(seq)
    assert "718" in sched._save_tracker
    assert sched.should_defer_free(seq) is True

    meta = sched.build_connector_meta()
    assert meta.requests[0].save_spec is not None
    save_operation = meta.requests[0].save_operation
    sched.request_finished(seq)
    assert "718" in sched._save_tracker

    sched.save_finished(save_operation)
    sched.request_finished(seq)
    assert sched.should_defer_free(seq) is False
    assert "718" not in sched._save_tracker


def test_prefill_chunk_is_cut_at_nearest_pending_sidecar_boundary():
    sched = _stateful_scheduler(hit=0)
    sched.sidecar_interval = 16_384
    seq = _stateful_seq(
        req_id=711,
        num_prompt_tokens=24_576,
        num_cached_tokens=12_288,
        group=2,
    )

    assert sched.adjust_prefill_chunk_after_alloc(seq, 8192) == 4096


def test_prefill_chunk_does_not_recut_committed_or_inflight_boundary():
    sched = _stateful_scheduler(hit=0)
    sched.sidecar_interval = 16_384
    seq = _stateful_seq(
        req_id=712,
        num_prompt_tokens=24_576,
        num_cached_tokens=12_288,
        group=2,
    )
    boundary_hash = _chained_prefix_hashes(seq.token_ids, 256, -1)[16_384]

    sched._committed_sidecar_hashes.add(boundary_hash)
    assert sched.adjust_prefill_chunk_after_alloc(seq, 8192) == 8192

    sched._committed_sidecar_hashes.clear()
    sched._sidecar_save_inflight["712"] = (
        SaveOperationId(seq.id, 0),
        16_384,
        boundary_hash,
    )
    assert sched.adjust_prefill_chunk_after_alloc(seq, 8192) == 8192


def test_partial_prefill_resumes_and_captures_next_boundary_after_inflight_commit():
    sched = _stateful_scheduler(hit=0)
    seq = _stateful_seq(
        req_id=731,
        num_prompt_tokens=24_576,
        num_cached_tokens=8192,
        group=2,
    )
    sched._save_tracker["731"] = [seq, 8192]

    first = sched.build_connector_meta().requests[0]
    assert first.slot_save_spec.boundary_tokens == 8192

    # The live SLOT was copied to connector-owned staging before the next
    # forward, so B1 publication does not pause progress. A second sidecar is
    # still suppressed until the exact B1 generation retires.
    seq.num_cached_tokens = 16_384
    assert sched._sidecar_save_candidate(seq, 16_384) is None

    sched.sidecar_save_finished(first.save_operation)

    second = sched.build_connector_meta().requests[0]
    assert second.slot_save_spec.boundary_tokens == 16_384


def test_sidecar_chunk_cut_preserves_earlier_load_handoff_cap():
    sched = _stateful_scheduler(hit=0)
    sched.sidecar_interval = 16_384
    seq = _stateful_seq(
        req_id=713,
        num_prompt_tokens=32_768,
        num_cached_tokens=12_288,
        group=2,
    )
    seq.offload_handoff_boundary_tokens = 20_000
    sched._handoff_loads.add("713")

    assert sched.adjust_prefill_chunk_after_alloc(seq, 16_000) == 4096


def test_full_prompt_hit_is_clamped_and_floored_before_load_spec():
    # A full-prompt hit is decremented so something is left to compute, and
    # then floored back onto a chunk boundary. Both steps are load-bearing:
    # LMCache resolves at chunk granularity, so the bare decrement (7 here,
    # 32767 on GLM-5.2 with chunk 64) names tokens the tier does not hold and
    # the load can only ever fail -- which parks the request in
    # WAITING_FOR_REMOTE_KVS and, since a failed load used to leave no record,
    # forever. chunk_size is 4, so 8 -> 7 -> 4.
    sched = _scheduler()
    sched._lookup_client = _LookupClient(hit=8)
    seq = SimpleNamespace(
        id=123,
        num_prompt_tokens=8,
        token_ids=list(range(8)),
        num_cached_tokens=0,
    )

    need, should_park = sched.get_num_new_matched_tokens(seq)

    assert need == 4
    assert should_park is True
    assert sched._load_specs[str(seq.id)].lmcache_cached_tokens == 4


def test_dsv4_failed_load_is_not_retried_for_the_same_request():
    # Same one-attempt rule as the dense layout: without it, `load_failed`
    # clears the pending load and the lookup memo, so the next scheduler pass
    # hits, parks, and fails again -- holding the request's KV blocks and its
    # concurrency slot for the life of the benchmark.
    sched = _scheduler()
    sched._lookup_client = _LookupClient(hit=6)
    seq = SimpleNamespace(
        id=125,
        num_prompt_tokens=8,
        token_ids=list(range(8)),
        num_cached_tokens=0,
        has_per_req_cache=False,
    )

    assert sched.get_num_new_matched_tokens(seq) == (4, True)
    assert sched.load_failed("125") is True
    assert sched._load_failed_seqs == {"125": seq}

    assert sched.get_num_new_matched_tokens(seq) == (0, False)
    assert sched.total_suppressed_load_retries == 1
    # Reported, not just counted: a suppressed retry is a silent hit-rate loss
    # -- the request serves correctly, from HBM, having skipped the tier -- so
    # the only way to see it in a running server is through the statistics dict.
    assert sched.get_statistics()["suppressed_load_retries"] == 1

    sched.request_finished(seq)
    assert sched._load_failed_seqs == {}


def test_lookup_miss_is_forwarded_for_worker_unpin():
    sched = _scheduler()
    seq = SimpleNamespace(
        id=124,
        num_prompt_tokens=8,
        token_ids=list(range(8)),
        num_cached_tokens=0,
    )

    need, should_park = sched.get_num_new_matched_tokens(seq)
    meta = sched.build_connector_meta()

    assert need == 0
    assert should_park is False
    assert meta.lookup_requests_in_step == ["124"]


def test_load_is_skipped_if_hbm_satisfies_after_allocation():
    sched = _scheduler()
    lookup = _LookupClient(hit=8)
    sched._lookup_client = lookup
    seq = SimpleNamespace(
        id=321,
        num_prompt_tokens=12,
        token_ids=list(range(12)),
        num_cached_tokens=0,
        block_table=[1, 2, 3],
    )

    need, should_park = sched.get_num_new_matched_tokens(seq)
    assert need == 8
    assert should_park is True

    # Prefix-cache allocation can discover a larger HBM hit than the lookup-time
    # snapshot. Scheme A should skip the CPU load before parking instead of
    # emitting a no-op load.
    seq.num_cached_tokens = 8
    sched.update_state_after_alloc(seq)
    assert sched.should_park_for_load_after_alloc(seq) is False
    meta = sched.build_connector_meta()

    assert meta.requests == []
    assert [req for req in meta.requests if req.load_spec is not None] == []
    assert meta.lookup_requests_in_step == ["321"]
    assert seq.offload_loaded_tokens == 8
    assert sched._save_tracker[str(seq.id)][1] == 8
    assert lookup.cleared == ["321"]
    assert str(seq.id) not in sched._load_specs
    assert str(seq.id) not in sched._reqs_need_recv


def test_lookup_time_hbm_satisfies_can_resave_locally_computed_prefix():
    sched = _scheduler()
    lookup = _LookupClient(hit=8)
    sched._lookup_client = lookup
    seq = SimpleNamespace(
        id=322,
        num_prompt_tokens=12,
        token_ids=list(range(12)),
        num_cached_tokens=8,
        block_table=[1, 2, 3],
    )

    need, should_park = sched.get_num_new_matched_tokens(seq)
    assert need == 0
    assert should_park is False

    sched.update_state_after_alloc(seq)
    meta1 = sched.build_connector_meta()

    assert len(meta1.requests) == 1
    assert meta1.requests[0].token_ids == list(range(8))
    assert meta1.requests[0].save_spec.skip_leading_tokens == 0
    assert meta1.lookup_requests_in_step == ["322"]
    assert sched._save_tracker[str(seq.id)][1] == 8
    assert lookup.cleared == ["322"]

    sched.save_finished(meta1.requests[0].save_operation)
    seq.num_cached_tokens = 12
    meta2 = sched.build_connector_meta()
    save_reqs = [req for req in meta2.requests if req.save_spec is not None]

    assert len(save_reqs) == 1
    assert save_reqs[0].token_ids == list(range(12))
    assert save_reqs[0].save_spec.skip_leading_tokens == 8


def test_unaligned_hbm_handoff_prefills_boundary_then_emits_load():
    sched = _scheduler()
    sched._min_load_tokens = 8
    lookup = _LookupClient(hit=16)
    sched._lookup_client = lookup
    seq = SimpleNamespace(
        id=657,
        num_prompt_tokens=20,
        token_ids=list(range(20)),
        num_cached_tokens=0,
        block_table=[1, 2, 3, 4, 5],
    )

    need, should_park = sched.get_num_new_matched_tokens(seq)
    assert need == 16
    assert should_park is True

    seq.num_cached_tokens = 6
    sched.update_state_after_alloc(seq)
    assert sched.should_park_for_load_after_alloc(seq) is False
    assert str(seq.id) in sched._handoff_loads
    assert seq.offload_handoff_boundary_tokens == 8
    assert seq.offload_loaded_tokens == 6
    assert sched.adjust_prefill_chunk_after_alloc(seq, 10) == 2

    handoff_meta = sched.build_connector_meta()
    assert handoff_meta.lookup_requests_in_step == []
    assert sched._lookup_in_step == ["657"]

    seq.num_cached_tokens = 8
    assert sched.should_park_partial_prefill_for_load(seq) is True
    meta = sched.build_connector_meta()
    load_reqs = [req for req in meta.requests if req.load_spec is not None]

    assert len(load_reqs) == 1
    req = load_reqs[0]
    assert req.req_id == 657
    assert req.token_ids == list(range(16))
    assert req.load_spec.hbm_cached_tokens == 8
    assert req.load_spec.lmcache_cached_tokens == 16
    assert meta.lookup_requests_in_step == ["657"]
    assert seq.offload_loaded_tokens == 16
    assert str(seq.id) not in sched._handoff_loads
    assert lookup.cleared == []


def test_unaligned_handoff_skips_if_boundary_remainder_is_too_small():
    sched = _scheduler()
    sched._min_load_tokens = 8
    lookup = _LookupClient(hit=12)
    sched._lookup_client = lookup
    seq = SimpleNamespace(
        id=658,
        num_prompt_tokens=16,
        token_ids=list(range(16)),
        num_cached_tokens=0,
        block_table=[1, 2, 3, 4],
    )

    need, should_park = sched.get_num_new_matched_tokens(seq)
    assert need == 12
    assert should_park is True

    seq.num_cached_tokens = 6
    sched.update_state_after_alloc(seq)
    assert sched.should_park_for_load_after_alloc(seq) is False

    assert str(seq.id) not in sched._handoff_loads
    assert str(seq.id) not in sched._load_specs
    assert str(seq.id) not in sched._reqs_need_recv
    assert seq.offload_loaded_tokens == 6
    assert lookup.cleared == ["658"]
    assert sched.build_connector_meta().lookup_requests_in_step == ["658"]


def test_load_is_skipped_if_aligned_hit_is_below_threshold():
    sched = _scheduler()
    sched._min_load_tokens = 8
    lookup = _LookupClient(hit=12)
    sched._lookup_client = lookup
    seq = SimpleNamespace(
        id=655,
        num_prompt_tokens=16,
        token_ids=list(range(16)),
        num_cached_tokens=0,
        block_table=[1, 2, 3, 4],
    )

    need, should_park = sched.get_num_new_matched_tokens(seq)
    assert need == 12
    assert should_park is True

    seq.num_cached_tokens = 8
    sched.update_state_after_alloc(seq)
    assert sched.should_park_for_load_after_alloc(seq) is False
    meta = sched.build_connector_meta()

    assert [req for req in meta.requests if req.load_spec is not None] == []
    assert meta.lookup_requests_in_step == ["655"]
    assert seq.offload_loaded_tokens == 8
    assert lookup.cleared == ["655"]


def test_aligned_large_hit_parks_and_emits_load_metadata():
    sched = _scheduler()
    sched._min_load_tokens = 8
    lookup = _LookupClient(hit=12)
    sched._lookup_client = lookup
    seq = SimpleNamespace(
        id=656,
        num_prompt_tokens=16,
        token_ids=list(range(16)),
        num_cached_tokens=0,
        block_table=[1, 2, 3, 4],
    )

    need, should_park = sched.get_num_new_matched_tokens(seq)
    assert need == 12
    assert should_park is True

    seq.num_cached_tokens = 4
    sched.update_state_after_alloc(seq)
    assert sched.should_park_for_load_after_alloc(seq) is True
    meta = sched.build_connector_meta()
    load_reqs = [req for req in meta.requests if req.load_spec is not None]

    assert len(load_reqs) == 1
    req = load_reqs[0]
    assert req.req_id == 656
    assert req.token_ids == list(range(12))
    assert req.block_ids == [1, 2, 3, 4]
    assert req.load_spec.hbm_cached_tokens == 4
    assert req.load_spec.lmcache_cached_tokens == 12
    assert meta.lookup_requests_in_step == ["656"]
    assert seq.offload_loaded_tokens == 12
    assert lookup.cleared == []


def test_loaded_prefix_is_not_saved_again_after_success():
    sched = _scheduler()
    sched._min_load_tokens = 8
    sched._lookup_client = _LookupClient(hit=12)
    seq = SimpleNamespace(
        id=659,
        num_prompt_tokens=16,
        token_ids=list(range(16)),
        num_cached_tokens=0,
        block_table=[1, 2, 3, 4],
    )

    need, should_park = sched.get_num_new_matched_tokens(seq)
    assert need == 12
    assert should_park is True

    seq.num_cached_tokens = 4
    sched.update_state_after_alloc(seq)
    assert sched.should_park_for_load_after_alloc(seq) is True

    load_meta = sched.build_connector_meta()
    assert len([req for req in load_meta.requests if req.load_spec is not None]) == 1
    assert [req for req in load_meta.requests if req.save_spec is not None] == []
    assert sched._save_tracker[str(seq.id)][1] == 12

    seq.num_cached_tokens = 16
    save_meta = sched.build_connector_meta()
    save_reqs = [req for req in save_meta.requests if req.save_spec is not None]

    assert len(save_reqs) == 1
    assert save_reqs[0].token_ids == list(range(16))
    assert save_reqs[0].save_spec.skip_leading_tokens == 12


def test_load_failure_allows_recomputed_hit_range_to_be_saved():
    sched = _scheduler()
    sched._min_load_tokens = 8
    sched._lookup_client = _LookupClient(hit=12)
    seq = SimpleNamespace(
        id=660,
        num_prompt_tokens=16,
        token_ids=list(range(16)),
        num_cached_tokens=0,
        block_table=[1, 2, 3, 4],
    )

    sched.get_num_new_matched_tokens(seq)
    seq.num_cached_tokens = 4
    sched.update_state_after_alloc(seq)
    assert sched.should_park_for_load_after_alloc(seq) is True
    load_meta = sched.build_connector_meta()
    load_operation = load_meta.requests[0].load_operation
    assert sched._save_tracker[str(seq.id)][1] == 12

    sched.load_failed(load_operation)
    assert sched._save_tracker[str(seq.id)][1] == 4

    seq.num_cached_tokens = 12
    save_meta = sched.build_connector_meta()
    save_reqs = [req for req in save_meta.requests if req.save_spec is not None]

    assert len(save_reqs) == 1
    assert save_reqs[0].token_ids == list(range(12))
    assert save_reqs[0].save_spec.skip_leading_tokens == 4


def test_worker_completes_noop_load_when_hbm_satisfies():
    conn = LMCacheOffloadConnector.__new__(LMCacheOffloadConnector)
    conn._lock = threading.Lock()
    conn._done_load = set()
    conn._failed_load = set()
    conn._done_save = set()
    conn._done_page_save = set()
    conn._failed_page_save = set()
    conn._engine = SimpleNamespace(unpinned=[])
    conn._engine.lookup_unpin = lambda lookup_id: conn._engine.unpinned.append(
        lookup_id
    )

    req = SimpleNamespace(
        req_id=321,
        token_ids=list(range(8)),
        block_ids=[1, 2, 3],
        load_spec=SimpleNamespace(hbm_cached_tokens=8, lmcache_cached_tokens=8),
    )

    conn._do_load_req(req)

    assert conn._done_load == {321}
    assert conn._failed_load == set()
    assert conn._engine.unpinned == ["321"]


def test_worker_load_terminal_paths_report_exact_operation_once():
    conn = LMCacheOffloadConnector.__new__(LMCacheOffloadConnector)
    conn._lock = threading.Lock()
    conn._done_load = set()
    conn._failed_load = set()
    conn._done_save = set()
    conn._done_page_save = set()
    conn._failed_page_save = set()
    conn._done_sidecar_save = set()
    conn._failed_sidecar_save = set()
    conn._pending_save_ops = {}
    conn._deferred_checkpoint_saves = []
    conn._checkpoint_staging_fences = {}
    conn._done_checkpoint_staging = set()
    conn._aborted_checkpoint_staging = set()
    conn._engine = SimpleNamespace(lookup_unpin=lambda _lookup_id: None)
    operation = LoadOperationId(322, 9)
    req = LMCacheReqMeta(
        req_id=322,
        token_ids=list(range(8)),
        block_ids=[1, 2],
        load_spec=SimpleNamespace(hbm_cached_tokens=8, lmcache_cached_tokens=8),
        load_operation=operation,
    )

    conn._do_load_req(req)
    conn._finish_rejected_load(req, None)

    output = conn.get_finished()
    assert output.finished_loading == set()
    assert output.failed_loading == {operation}
    assert conn.get_finished().is_empty()


def test_worker_unpins_only_lookups_without_an_emitted_load():
    class _Executor:
        def __init__(self) -> None:
            self.calls = []

        def submit(self, *args) -> None:
            self.calls.append(args)

    class _Engine:
        def __init__(self) -> None:
            self.unpinned = []

        def lookup_unpin(self, lookup_id) -> None:
            self.unpinned.append(lookup_id)

    conn = LMCacheOffloadConnector.__new__(LMCacheOffloadConnector)
    conn._do_load = True
    conn._do_save = False
    conn._engine = _Engine()
    conn._load_executor = _Executor()
    metadata = LMCacheOffloadMetadata()
    metadata.lookup_requests_in_step = ["skipped", "loading"]
    metadata.add_request(
        LMCacheReqMeta(
            req_id="loading",
            token_ids=list(range(8)),
            block_ids=[1, 2],
            load_spec=SimpleNamespace(
                hbm_cached_tokens=4,
                lmcache_cached_tokens=8,
            ),
        )
    )

    conn.start_load_kv(metadata)

    assert conn._engine.unpinned == ["skipped"]
    assert len(conn._load_executor.calls) == 1


def test_worker_reports_unaligned_hbm_load_as_failed_without_exception():
    conn = LMCacheOffloadConnector.__new__(LMCacheOffloadConnector)
    conn._lock = threading.Lock()
    conn._done_load = set()
    conn._failed_load = set()
    conn._done_save = set()
    conn._done_page_save = set()
    conn._failed_page_save = set()
    conn.chunk_size = 4
    conn._engine = SimpleNamespace(unpinned=[])
    conn._engine.lookup_unpin = lambda lookup_id: conn._engine.unpinned.append(
        lookup_id
    )

    req = SimpleNamespace(
        req_id=654,
        token_ids=list(range(12)),
        block_ids=[1, 2, 3],
        load_spec=SimpleNamespace(hbm_cached_tokens=6, lmcache_cached_tokens=12),
    )

    conn._do_load_req(req)

    assert conn._done_load == set()
    assert conn._failed_load == {654}
    assert conn._engine.unpinned == ["654"]


def test_worker_save_uses_lmcache_engine_store():
    import torch

    if not hasattr(torch, "tensor"):
        pytest.skip("real torch is unavailable")

    class _Engine:
        def __init__(self) -> None:
            self.calls = []

        def store(self, tokens, mask=None, **kwargs) -> None:
            self.calls.append((tokens.tolist(), mask.tolist(), kwargs))

    conn = LMCacheOffloadConnector.__new__(LMCacheOffloadConnector)
    conn._lock = threading.Lock()
    conn._done_save = set()
    conn._done_page_save = set()
    conn._failed_page_save = set()
    conn._pending_save_ops = {}
    conn._pending_legacy_save_ops = {}
    conn._save_req_locks = {}
    conn.chunk_size = 4
    conn._engine = _Engine()

    req = SimpleNamespace(
        req_id=987,
        cache_salt="",
        token_ids=list(range(12)),
        block_ids=[3, 4, 5],
        is_last_prefill=True,
        save_spec=SimpleNamespace(skip_leading_tokens=4),
    )

    req_lock = conn._begin_save_operation(req.req_id)
    conn._run_save_req(req, None, None, req_lock)

    assert conn._done_save == {987}
    assert len(conn._engine.calls) == 1
    tokens, mask, kwargs = conn._engine.calls[0]
    assert tokens == list(range(12))
    assert mask == [False, False, False, False] + [True] * 8
    assert kwargs["block_ids"] == [3, 4, 5]
    assert kwargs["req_id"] == "987"


def test_worker_save_waits_for_forward_event_before_store():
    import torch

    if not hasattr(torch, "tensor"):
        pytest.skip("real torch is unavailable")

    order = []

    class _Event:
        def synchronize(self) -> None:
            order.append("forward-ready")

    class _Engine:
        def store(self, *args, **kwargs) -> None:
            order.append("store")

    conn = LMCacheOffloadConnector.__new__(LMCacheOffloadConnector)
    conn._lock = threading.Lock()
    conn._done_save = set()
    conn._done_page_save = set()
    conn._failed_page_save = set()
    conn._pending_save_ops = {}
    conn._pending_legacy_save_ops = {}
    conn._save_req_locks = {}
    conn.chunk_size = 4
    conn._engine = _Engine()

    req = SimpleNamespace(
        req_id=988,
        cache_salt="",
        token_ids=list(range(8)),
        block_ids=[3, 4],
        is_last_prefill=True,
        save_spec=SimpleNamespace(skip_leading_tokens=0),
    )

    req_lock = conn._begin_save_operation(req.req_id)
    conn._run_save_req(req, _Event(), None, req_lock)

    assert order == ["forward-ready", "store"]
    assert conn._done_save == {988}


@pytest.mark.parametrize(
    "cache_salt, configs", [("", None), ("11", {"lmcache.tag.cache_salt": "11"})]
)
def test_worker_load_uses_lmcache_engine_retrieve_and_marks_done(cache_salt, configs):
    import torch

    if not hasattr(torch, "tensor"):
        pytest.skip("real torch is unavailable")

    class _Engine:
        def __init__(self) -> None:
            self.calls = []
            self.unpinned = []

        def retrieve(self, tokens, mask=None, **kwargs):
            self.calls.append((tokens.tolist(), mask.tolist(), kwargs))
            return torch.tensor([False] * 4 + [True] * 8, dtype=torch.bool)

        def lookup_unpin(self, lookup_id) -> None:
            self.unpinned.append(lookup_id)

    conn = LMCacheOffloadConnector.__new__(LMCacheOffloadConnector)
    conn._lock = threading.Lock()
    conn._done_load = set()
    conn._failed_load = set()
    conn._done_save = set()
    conn._done_page_save = set()
    conn._failed_page_save = set()
    conn.chunk_size = 4
    conn._engine = _Engine()

    req = SimpleNamespace(
        req_id=988,
        cache_salt=cache_salt,
        token_ids=list(range(16)),
        block_ids=[3, 4, 5, 6],
        load_spec=SimpleNamespace(hbm_cached_tokens=4, lmcache_cached_tokens=12),
    )

    conn._do_load_req(req)

    assert conn._done_load == {988}
    assert conn._failed_load == set()
    assert conn._engine.unpinned == ["988"]
    tokens, mask, kwargs = conn._engine.calls[0]
    assert tokens == list(range(12))
    assert mask == [False, False, False, False] + [True] * 8
    assert kwargs["block_ids"] == [3, 4, 5, 6]
    assert kwargs["req_id"] == "988"
    assert kwargs.get("request_configs") == configs


def test_worker_load_partial_retrieve_marks_failed():
    import torch

    if not hasattr(torch, "tensor"):
        pytest.skip("real torch is unavailable")

    class _Engine:
        def __init__(self) -> None:
            self.unpinned = []

        def retrieve(self, tokens, mask=None, **kwargs):
            return torch.tensor([False] * 4 + [True] * 4 + [False] * 4)

        def lookup_unpin(self, lookup_id) -> None:
            self.unpinned.append(lookup_id)

    conn = LMCacheOffloadConnector.__new__(LMCacheOffloadConnector)
    conn._lock = threading.Lock()
    conn._done_load = set()
    conn._failed_load = set()
    conn._done_save = set()
    conn._done_page_save = set()
    conn._failed_page_save = set()
    conn.chunk_size = 4
    conn._engine = _Engine()

    req = SimpleNamespace(
        req_id=989,
        token_ids=list(range(16)),
        block_ids=[3, 4, 5, 6],
        load_spec=SimpleNamespace(hbm_cached_tokens=4, lmcache_cached_tokens=12),
    )

    conn._do_load_req(req)

    assert conn._done_load == set()
    assert conn._failed_load == {989}
    assert conn._engine.unpinned == ["989"]


def test_load_exception_is_reported_as_failed_recving():
    conn = LMCacheOffloadConnector.__new__(LMCacheOffloadConnector)
    conn._lock = threading.Lock()
    conn._done_load = set()
    conn._done_save = set()
    conn._done_page_save = set()
    conn._failed_page_save = set()
    conn._failed_load = set()
    req = SimpleNamespace(req_id=42)

    def boom(_req):
        raise RuntimeError("load failed")

    conn._guard("load", boom, req)

    assert conn._done_load == set()
    assert conn._failed_load == {42}


def test_aggregator_emits_failed_recving_if_any_worker_failed():
    agg = KVOutputAggregator(world_size=2)

    result = agg.aggregate(
        [
            KVConnectorOutput(finished_recving={77}),
            KVConnectorOutput(failed_recving={77}),
        ]
    )

    assert result.finished_recving == set()
    assert result.failed_recving == {77}


def test_aggregator_failure_overrides_late_success():
    agg = KVOutputAggregator(world_size=2)

    result = agg.aggregate(
        [
            KVConnectorOutput(finished_recving={77}, failed_recving={77}),
            KVConnectorOutput(finished_recving={77}),
        ]
    )

    assert result.finished_recving == set()
    assert result.failed_recving == {77}
    assert agg.pending_count == (0, 0)


def test_save_inflight_defers_free_until_save_finishes():
    sched = _scheduler()
    seq = SimpleNamespace(
        id=9,
        token_ids=list(range(8)),
        block_table=[3, 4],
        num_prompt_tokens=8,
        num_cached_tokens=8,
        prefix_hashes_published=True,
    )
    sched._save_tracker[str(seq.id)] = [seq, 0]

    meta = sched.build_connector_meta()

    assert len(meta.requests) == 1
    assert meta.requests[0].save_spec is not None
    assert sched.should_defer_free(seq) is True

    sched.save_finished(meta.requests[0].save_operation)

    assert sched.should_defer_free(seq) is False


def test_pending_work_tracks_undispatched_loads_and_unreported_saves():
    # The engine keeps its idle drain alive on this, so it has to stay true
    # from the moment a load is queued until the matching save reports back.
    sched = _scheduler()
    assert sched.has_pending_work() is False

    sched._reqs_need_recv["9"] = object()
    assert sched.has_pending_work() is True

    sched._reqs_need_recv.clear()
    sched._save_inflight["9"] = {9}
    assert sched.has_pending_work() is True

    sched.save_finished(9)
    assert sched.has_pending_work() is False


@pytest.mark.parametrize("send_first", [False, True])
def test_chunked_prefill_save_uses_computed_frontier_and_serializes_inflight(
    send_first,
):
    sched = _scheduler()
    seq = SimpleNamespace(
        id=10,
        token_ids=list(range(12)),
        block_table=[3, 4, 5],
        num_prompt_tokens=12,
        num_cached_tokens=8,
        is_partial_prefill=True,
    )
    sched._save_tracker[str(seq.id)] = [seq, 0]

    meta1 = sched.build_connector_meta()

    assert len(meta1.requests) == 1
    assert len(meta1.requests[0].token_ids) == 8
    assert meta1.requests[0].save_spec.skip_leading_tokens == 0
    assert meta1.requests[0].is_last_prefill is False
    assert sched.should_defer_free(seq) is True

    seq.num_cached_tokens = 12
    seq.is_partial_prefill = False
    meta2 = sched.build_connector_meta()
    assert len(meta2.requests) == 0

    # The producer finishes with one save in flight and a suffix not yet issued.
    # The `multi=[mooncake, lmcache_offload]` composite ORs the send's claim
    # with offload's, so either one alone keeps the source alive.
    pending_send = {str(seq.id)}
    freed = []
    engine_sched = Scheduler.__new__(Scheduler)
    engine_sched._early_load = EarlyLoadState()
    engine_sched.deferred_free_blocks = {seq.id: seq}
    engine_sched.block_manager = SimpleNamespace(deallocate=freed.append)
    engine_sched.kv_connector = SimpleNamespace(
        is_producer=True,
        is_offload=True,
        process_completions=sched.process_completions,
        should_defer_free=lambda s: (
            str(s.id) in pending_send or sched.should_defer_free(s)
        ),
        send_finished=lambda rid: pending_send.discard(str(rid)),
    )
    report = engine_sched._update_from_kv_xfer_finished
    if send_first:
        report(KVConnectorOutput(finished_sending={seq.id}))
        assert not freed

    first_save = meta1.requests[0].save_operation
    report(KVConnectorOutput(finished_saving={first_save}))
    assert str(seq.id) not in sched._save_inflight
    assert not freed  # The undispatched suffix still owns the source blocks.
    meta3 = sched.build_connector_meta()

    assert len(meta3.requests) == 1
    assert len(meta3.requests[0].token_ids) == 12
    assert meta3.requests[0].save_spec.skip_leading_tokens == 8
    assert meta3.requests[0].is_last_prefill is True

    report(KVConnectorOutput(finished_saving={first_save}))  # Stale generation.
    assert not freed
    report(KVConnectorOutput(finished_saving={meta3.requests[0].save_operation}))
    if not send_first:
        assert not freed  # All saves finished, but the send still owns blocks.
        report(KVConnectorOutput(finished_sending={seq.id}))
    assert freed == [seq]
    assert not engine_sched.deferred_free_blocks


def test_each_dispatched_save_gets_a_full_source_retention_window():
    """A deferred request dispatches its chunks serially, so the retention
    clock cannot be stamped once at park time.

    `_reconcile_stalled_deferred_saves` abandons a save older than
    `save_abandon_timeout_s()`. One stamp used to be enough (one save per
    finished request); now generation k+1 would inherit the remains of
    generation 1's window -- and `abandon_save` cannot cancel the worker's
    running `store()`, so its source would be freed mid-copy.
    """
    import time as _time

    sched = _scheduler()
    seq = SimpleNamespace(
        id=11,
        token_ids=list(range(12)),
        block_table=[3, 4, 5],
        num_prompt_tokens=12,
        num_cached_tokens=8,
        is_partial_prefill=True,
    )
    sched._save_tracker[str(seq.id)] = [seq, 0]

    first = sched.build_connector_meta().requests[0]
    # The request finishes and is parked; the scheduler stamps the clock.
    parked_at = _time.monotonic() - 1000.0
    seq._deferred_save_at = parked_at
    seq.num_cached_tokens = 12
    seq.is_partial_prefill = False

    sched.save_finished(first.save_operation)
    suffix = sched.build_connector_meta().requests[0]

    assert suffix.save_spec.skip_leading_tokens == 8, "this is a later generation"
    assert (
        seq._deferred_save_at > parked_at
    ), "the suffix save needs its own window, or the reclaimer frees it mid-copy"

    # A request still in `running` has no clock; arming one here would hand the
    # reclaimer a sequence it must not touch.
    sched._refresh_save_reclaim_clock(SimpleNamespace(id=12))


def test_finished_saving_releases_deferred_free_with_string_req_id():
    class _BlockManager:
        def __init__(self) -> None:
            self.deallocated = []

        def deallocate(self, seq) -> None:
            self.deallocated.append(seq.id)

    class _Connector(_OffloadMixinStub):
        is_producer = False
        is_offload = True

        def __init__(self) -> None:
            self.inflight = {"9"}

        def save_finished(self, req_id) -> None:
            self.inflight.discard(str(req_id))

        def should_defer_free(self, seq) -> bool:
            return str(seq.id) in self.inflight

    sched = Scheduler.__new__(Scheduler)

    sched._early_load = EarlyLoadState()
    sched.block_manager = _BlockManager()
    sched.kv_connector = _Connector()
    seq = SimpleNamespace(id=9)
    sched.deferred_free_blocks = {seq.id: seq}

    sched._update_from_kv_xfer_finished(KVConnectorOutput(finished_saving={"9"}))

    assert sched.block_manager.deallocated == [9]
    assert sched.deferred_free_blocks == {}


@pytest.mark.parametrize("send_first", [False, True])
def test_producer_waits_for_send_and_final_save(send_first):
    class Connector(_OffloadMixinStub):
        is_producer = True
        is_offload = True
        pending_save = True  # Also represents a final save not yet dispatched.
        pending_send = True

        def save_finished(self, req_id):
            self.pending_save = False

        def send_finished(self, req_id):
            self.pending_send = False

        def should_defer_free(self, seq):
            return self.pending_save or self.pending_send

    host = Scheduler.__new__(Scheduler)

    host._early_load = EarlyLoadState()
    host.kv_connector = Connector()
    freed = []
    host.block_manager = SimpleNamespace(deallocate=lambda seq: freed.append(seq.id))
    seq = SimpleNamespace(id=9)
    host.deferred_free_blocks = {9: seq}
    send = KVConnectorOutput(finished_sending={9})
    save = KVConnectorOutput(finished_saving={"9"})
    first, last = (send, save) if send_first else (save, send)
    host._update_from_kv_xfer_finished(first)
    assert freed == []
    assert host.deferred_free_blocks == {9: seq}
    host._update_from_kv_xfer_finished(last)
    assert freed == [9]
    assert host.deferred_free_blocks == {}


def test_finished_recv_matches_string_req_id():
    sched = Scheduler.__new__(Scheduler)
    sched._early_load = EarlyLoadState()
    sched.finished_recving_kv_req_ids = ["123"]
    # kv_events disabled: skip the remote-store recording path so this test
    # only exercises string/int req_id matching in _pop_req_id.
    sched.block_manager = SimpleNamespace(kv_events_enabled=False)

    assert sched._update_waiting_for_remote_kv(SimpleNamespace(id=123)) is True
    assert sched.finished_recving_kv_req_ids == []


# ── MLA (DeepSeek R1/V3, Kimi) offload support ──────────────────────────────
#
# MLA stores a single per-layer latent cache viewed token-major as
# ``(num_blocks * block_size, 1, latent)`` with no separate V/scale tensors,
# so a segment's dim 0 is the *token* count, not the block count. The codec
# must therefore take num_blocks explicitly and derive per-block byte strides
# from it (segment_bytes / num_blocks) rather than assuming dim 0 == blocks.


def _install_byte_addressing_fused(codec: DenseKVByteCodec) -> None:
    """Mock fused staging that addresses each physical block as a raw byte
    slice — block ``b`` maps to bytes ``[b*nbytes : (b+1)*nbytes]`` of the
    flattened segment, exactly like the Triton kernel. Unlike the block-major
    ``_install_fake_fused_chunk_major`` (which index_selects on dim 0), this is
    correct for MLA's token-major single-tensor layout."""

    def _pack(
        segments, seg_block_bytes, chunk_block_counts, flat_block_ids, device_buf
    ) -> None:
        offset = 0
        cursor = 0
        for count in chunk_block_counts:
            ids = flat_block_ids[cursor : cursor + count]
            cursor += count
            for seg, nbytes in zip(segments, seg_block_bytes):
                flat = seg.view(torch.uint8).reshape(-1)
                for b in ids:
                    device_buf[offset : offset + nbytes].copy_(
                        flat[b * nbytes : (b + 1) * nbytes]
                    )
                    offset += nbytes

    def _unpack(
        device_buf, segments, seg_block_bytes, chunk_block_counts, flat_block_ids
    ) -> None:
        offset = 0
        cursor = 0
        for count in chunk_block_counts:
            ids = flat_block_ids[cursor : cursor + count]
            cursor += count
            for seg, nbytes in zip(segments, seg_block_bytes):
                flat = seg.view(torch.uint8).reshape(-1)
                for b in ids:
                    flat[b * nbytes : (b + 1) * nbytes].copy_(
                        device_buf[offset : offset + nbytes]
                    )
                    offset += nbytes

    def _prepare(segments, seg_block_bytes, groups, device):
        normalized = tuple(
            (tuple(chunk_block_counts), tuple(flat_block_ids))
            for chunk_block_counts, flat_block_ids in groups
        )
        return SimpleNamespace(
            segments=segments,
            seg_block_bytes=seg_block_bytes,
            groups=normalized,
            device=device,
            group_count=len(normalized),
            upload_count=int(any(ids for _counts, ids in normalized)),
        )

    def _pack_prepared(prepared, group_index, device_buf):
        counts, ids = prepared.groups[group_index]
        _pack(
            prepared.segments,
            prepared.seg_block_bytes,
            counts,
            ids,
            device_buf,
        )

    def _unpack_prepared(prepared, group_index, device_buf):
        counts, ids = prepared.groups[group_index]
        _unpack(
            device_buf,
            prepared.segments,
            prepared.seg_block_bytes,
            counts,
            ids,
        )

    codec._fused_kv_staging = SimpleNamespace(
        fused_pack_chunk_major=_pack,
        fused_unpack_chunk_major=_unpack,
        prepare_chunk_major_groups=_prepare,
        fused_pack_chunk_major_prepared=_pack_prepared,
        fused_unpack_chunk_major_prepared=_unpack_prepared,
    )


def test_codec_mla_token_major_block_accounting():
    import torch

    if not hasattr(torch, "arange"):
        pytest.skip("real torch is unavailable")

    num_blocks, block_size, latent = 4, 2, 3
    # MLA: single latent k_cache, token-major (num_blocks*block_size, 1, latent),
    # no V / scale tensors.
    kv_caches = {
        "l0": KVCacheTensor(
            layer_num=0,
            k_cache=torch.arange(
                num_blocks * block_size * latent, dtype=torch.uint8
            ).reshape(num_blocks * block_size, 1, latent),
            v_cache=None,
            k_scale=None,
            v_scale=None,
        )
    }
    codec = DenseKVByteCodec(kv_caches, num_blocks=num_blocks)

    # Block count comes from the explicit arg, not tensor.shape[0] (= tokens).
    assert codec.num_blocks == num_blocks
    # One scheduler block spans block_size tokens of `latent` bytes each.
    assert codec.bytes_per_block == block_size * latent

    # A segment whose element count is not divisible by num_blocks is rejected.
    with pytest.raises(ValueError):
        DenseKVByteCodec(
            {
                "l0": KVCacheTensor(
                    layer_num=0,
                    k_cache=torch.arange(7, dtype=torch.uint8),
                    v_cache=None,
                    k_scale=None,
                    v_scale=None,
                )
            },
            num_blocks=num_blocks,
        )


def test_codec_mla_round_trip_byte_identical():
    import torch

    if not hasattr(torch, "arange"):
        pytest.skip("real torch is unavailable")

    num_blocks, block_size, latent = 4, 2, 3
    n = num_blocks * block_size * latent
    original = torch.arange(n, dtype=torch.uint8).reshape(
        num_blocks * block_size, 1, latent
    )
    kv_caches = {
        "l0": KVCacheTensor(
            layer_num=0,
            k_cache=original.clone(),
            v_cache=None,
            k_scale=None,
            v_scale=None,
        )
    }
    codec = DenseKVByteCodec(kv_caches, num_blocks=num_blocks)
    _install_byte_addressing_fused(codec)

    block_id_groups = [[0, 1], [2, 3]]
    device_buf = torch.empty(
        num_blocks * codec.bytes_per_block, dtype=torch.uint8, device=codec.device
    )

    # Gather: each physical block is block_size*latent contiguous bytes.
    codec.gpu_to_chunk_major_device_buffer(device_buf, block_id_groups)
    flat = original.view(torch.uint8).reshape(num_blocks, -1)
    expected = torch.cat([flat[0], flat[1], flat[2], flat[3]])
    assert torch.equal(device_buf.cpu(), expected.cpu())

    # Scatter back into a zeroed cache reproduces the original byte-for-byte.
    kv_caches["l0"].k_cache.zero_()
    codec.chunk_major_device_buffer_to_gpu(device_buf, block_id_groups)
    assert torch.equal(kv_caches["l0"].k_cache, original)


def test_codec_dsa_includes_index_cache_segment():
    import torch

    if not hasattr(torch, "arange"):
        pytest.skip("real torch is unavailable")

    num_blocks, block_size, latent, index_dim = 4, 2, 3, 5
    k_cache = torch.arange(num_blocks * block_size * latent, dtype=torch.uint8).reshape(
        num_blocks * block_size, 1, latent
    )
    # Block-major indexer cache (num_blocks, block_size, index_dim).
    index_cache = torch.arange(
        num_blocks * block_size * index_dim, dtype=torch.uint8
    ).reshape(num_blocks, block_size, index_dim)
    kv_caches = {
        "l0": KVCacheTensor(
            layer_num=0,
            k_cache=k_cache.clone(),
            v_cache=None,
            k_scale=None,
            v_scale=None,
            index_cache=index_cache.clone(),
        )
    }
    codec = DenseKVByteCodec(kv_caches, num_blocks=num_blocks)
    mla_only = block_size * latent
    index_only = block_size * index_dim
    assert codec.bytes_per_block == mla_only + index_only

    _install_byte_addressing_fused(codec)
    # Stage every block (two chunks) so the round trip below can assert the full
    # tensor is restored.
    block_id_groups = [[0, 1], [2, 3]]
    device_buf = torch.empty(
        num_blocks * codec.bytes_per_block, dtype=torch.uint8, device=codec.device
    )
    codec.gpu_to_chunk_major_device_buffer(device_buf, block_id_groups)

    k_flat = k_cache.view(torch.uint8).reshape(num_blocks, -1)
    idx_flat = index_cache.reshape(num_blocks, -1)
    # Staging is segment-major within a chunk (see DenseKVByteCodec docstring and
    # the Triton kernel's ``segment_prefix_bytes[seg] * nblocks`` base): within
    # each chunk it is all K blocks, then all index blocks.
    expected = torch.cat(
        [
            k_flat[0],
            k_flat[1],
            idx_flat[0],
            idx_flat[1],
            k_flat[2],
            k_flat[3],
            idx_flat[2],
            idx_flat[3],
        ],
    )
    assert torch.equal(device_buf.cpu(), expected.cpu())

    kv_caches["l0"].k_cache.zero_()
    kv_caches["l0"].index_cache.zero_()
    codec.chunk_major_device_buffer_to_gpu(device_buf, block_id_groups)
    assert torch.equal(kv_caches["l0"].k_cache, k_cache)
    assert torch.equal(kv_caches["l0"].index_cache, index_cache)


def test_codec_dsa_fp8_multilayer_including_mtp_round_trip():
    """GLM-5.2 realistic geometry: an ``fp8`` indexer cache
    (``aligned_index_dim=144``) alongside the token-major MLA latent (576),
    across main *and* MTP layers.

    For GLM-5.2 the MTP draft is MLA, so it shares the target's KV pool and is
    bound by the main attention builder exactly like a decoder layer (no
    ``eagle3_draft_builder``); its ``index_cache`` therefore reaches the codec
    as just another registered layer. This asserts the codec moves the fp8
    index segment byte-exact for every layer. Bytes are compared through a
    ``uint8`` view so fp8 NaN bit patterns (which are ``!=`` themselves) do not
    make a byte-identical round trip look unequal.
    """
    import torch

    if not hasattr(torch, "arange"):
        pytest.skip("real torch is unavailable")
    fp8 = getattr(torch, "float8_e4m3fn", None)
    if fp8 is None:
        pytest.skip("fp8 dtype unavailable")

    num_blocks, block_size = 4, 2
    latent, aligned_index_dim = 576, 144  # DeepSeek-V3.2 / GLM-5.2 real dims

    def _make_layer(seed: int):
        # MLA latent: token-major (num_blocks*block_size, 1, latent).
        k = (
            torch.arange(num_blocks * block_size * latent, dtype=torch.uint8) + seed
        ).reshape(num_blocks * block_size, 1, latent)
        # Indexer: block-major (num_blocks, block_size, aligned_index_dim), fp8.
        idx = (
            (
                torch.arange(
                    num_blocks * block_size * aligned_index_dim, dtype=torch.uint8
                )
                + seed * 7
            )
            .view(fp8)
            .reshape(num_blocks, block_size, aligned_index_dim)
        )
        return k, idx

    # layer_0/layer_1 are decoder layers; layer_2 stands in for the MTP layer,
    # which shares the pool and is registered identically.
    layers = {f"layer_{i}": _make_layer(i) for i in range(3)}
    kv_caches = {
        name: KVCacheTensor(
            layer_num=int(name.removeprefix("layer_")),
            k_cache=k.clone(),
            v_cache=None,
            k_scale=None,
            v_scale=None,
            index_cache=idx.clone(),
        )
        for name, (k, idx) in layers.items()
    }
    codec = DenseKVByteCodec(kv_caches, num_blocks=num_blocks)

    per_block = block_size * latent + block_size * aligned_index_dim
    assert codec.bytes_per_block == len(layers) * per_block

    _install_byte_addressing_fused(codec)
    block_id_groups = [[0, 1], [2, 3]]
    device_buf = torch.empty(
        num_blocks * codec.bytes_per_block, dtype=torch.uint8, device=codec.device
    )
    codec.gpu_to_chunk_major_device_buffer(device_buf, block_id_groups)

    # Wipe every segment (via the uint8 view for fp8) and scatter back.
    for cache in kv_caches.values():
        cache.k_cache.zero_()
        cache.index_cache.view(torch.uint8).zero_()
    codec.chunk_major_device_buffer_to_gpu(device_buf, block_id_groups)

    for name, (k, idx) in layers.items():
        assert torch.equal(kv_caches[name].k_cache, k)
        assert torch.equal(
            kv_caches[name].index_cache.view(torch.uint8),
            idx.view(torch.uint8),
        )


def test_scheduler_offload_statistics_are_cumulative():
    sched = _scheduler()
    sched._load_inflight_tokens["1"] = 8192
    sched._save_inflight_tokens["2"] = 4096

    sched.load_finished("1")
    sched.save_finished("2")

    assert sched.get_statistics() == {
        "load_requests": 1,
        "loaded_tokens": 8192,
        "load_failures": 0,
        "save_requests": 1,
        "saved_tokens": 4096,
        "loads_pending": 0,
        "saves_pending": 0,
        "suppressed_load_retries": 0,
        "lookups_skipped_by_memo": 0,
    }


def test_sidecar_only_save_statistics_use_exact_generation_once():
    sched = _scheduler()
    operation = SaveOperationId(2, 4)
    stale = SaveOperationId(2, 3)
    sched._track_save_statistics(operation, 0)
    sched._sidecar_save_inflight["2"] = (operation, 8192, 0x1234)

    sched.save_finished(stale)
    assert sched.get_statistics()["saves_pending"] == 1
    assert sched.get_statistics()["save_requests"] == 0

    sched.save_finished(operation)
    sched.save_finished(operation)

    assert sched.get_statistics()["saves_pending"] == 0
    assert sched.get_statistics()["save_requests"] == 1
    assert sched.get_statistics()["saved_tokens"] == 0


def test_request_cleanup_drops_abandoned_load_statistics():
    sched = _scheduler()
    seq = SimpleNamespace(id=3)
    operation = LoadOperationId(seq.id, 7)
    sched._load_lifecycles["3"] = seq
    sched._active_load_operations["3"] = (seq, operation)
    sched._track_load_statistics(operation, 4096)

    sched.request_finished(seq)

    assert sched.get_statistics()["loads_pending"] == 0
    assert sched.get_statistics()["load_requests"] == 0
    assert sched.get_statistics()["load_failures"] == 0


# ---------------------------------------------------------------------------
# CPU budget split across PP stages
# ---------------------------------------------------------------------------


def _pp_config(pp_rank: int, pp_size: int, num_hidden: int, draft_layers: int | None):
    spec = None
    if draft_layers is not None:
        spec = SimpleNamespace(
            draft_model_hf_config=SimpleNamespace(num_nextn_predict_layers=draft_layers)
        )
    return SimpleNamespace(
        pipeline_parallel_size=pp_size,
        hf_config=SimpleNamespace(num_hidden_layers=num_hidden),
        parallel_config=SimpleNamespace(pipeline_parallel_rank=pp_rank),
        speculative_config=spec,
    )


def _budgets(pp_size, num_hidden, draft_layers, configured=256.0, partition=None):
    from atom.kv_transfer.offload import config as offcfg

    out = []
    for rank in range(pp_size):
        cfg = SimpleNamespace(max_local_cpu_size=configured)
        offcfg.scale_cpu_size_for_pp(
            cfg, _pp_config(rank, pp_size, num_hidden, draft_layers)
        )
        out.append(cfg.max_local_cpu_size)
    return out


def test_cpu_budget_split_preserves_total_and_equalizes_horizon(monkeypatch):
    # Even split, no spec: every stage holds the same layers, so equal budgets.
    budgets = _budgets(pp_size=4, num_hidden=80, draft_layers=None)
    assert budgets == pytest.approx([256.0] * 4)
    assert sum(budgets) == pytest.approx(1024.0)


def test_cpu_budget_split_counts_the_draft_layer_on_the_last_stage(monkeypatch):
    # Last stage binds the draft KV layer, so its budget must cover 19
    # layers, not 18.
    import atom.models.utils as model_utils
    from atom.kv_transfer.offload import config as offcfg

    partition = [20, 20, 20, 18]
    starts = [0, 20, 40, 60]

    def fake_pp_indices(num_layers, rank, size):
        return (starts[rank], starts[rank] + partition[rank])

    monkeypatch.setattr(model_utils, "get_pp_indices", fake_pp_indices)
    monkeypatch.setattr(offcfg, "get_pp_indices", fake_pp_indices, raising=False)

    budgets = _budgets(pp_size=4, num_hidden=78, draft_layers=1)
    local = [20, 20, 20, 19]
    horizons = [b / n for b, n in zip(budgets, local)]

    assert sum(budgets) == pytest.approx(1024.0)
    assert horizons == pytest.approx([horizons[0]] * 4)
    assert budgets[3] < budgets[0]


def _m31_pp4_config(pp_rank: int):
    """MiniMax-M3.1-Flash under PP4 x TP1 with its DSpark drafter, whose config
    says `num_nextn_predict_layers: 0` and holds five layers of KV."""
    text = SimpleNamespace(
        num_hidden_layers=60,
        num_key_value_heads=4,
        num_attention_heads=64,
        hidden_size=6144,
        head_dim=128,
        sparse_attention_config={
            "sparse_attention_freq": [1] * 60,
            "sparse_index_dim": 128,
        },
    )
    draft = SimpleNamespace(
        num_hidden_layers=5,
        num_key_value_heads=4,
        head_dim=128,
        num_nextn_predict_layers=0,
    )
    return SimpleNamespace(
        hf_config=SimpleNamespace(text_config=text, num_hidden_layers=60),
        tensor_parallel_size=1,
        pipeline_parallel_size=4,
        kv_cache_dtype="fp8",
        index_cache_dtype="v4g_fp4",
        parallel_config=SimpleNamespace(pipeline_parallel_rank=pp_rank),
        speculative_config=SimpleNamespace(draft_model_hf_config=draft),
    )


@pytest.mark.parametrize("split", [(17, 17, 17, 9), (15, 15, 15, 15)])
@pytest.mark.parametrize("by_bytes", [False, True])
def test_m31_pp4_stages_reach_one_token_horizon_split_by_kv_bytes(
    monkeypatch, split, by_bytes
):
    """Every PP stage's LMCache chunk holds its own layers' KV, and the last
    stage's the drafter's too (5,280 B/token): a split by layer count leaves the
    last stage the shortest horizon, which every load is cut to."""
    import atom.models.utils as model_utils
    from atom import config as config_mod
    from atom.kv_transfer.offload import config as offcfg

    monkeypatch.setenv("ATOM_M3_SPARSE_KV_NVFP4", "1")
    monkeypatch.setattr(config_mod, "_is_minimax_m3_config", lambda hf: True)
    starts = [sum(split[:i]) for i in range(4)]
    monkeypatch.setattr(
        model_utils,
        "get_pp_indices",
        lambda n, r, s: (starts[r], starts[r] + split[r]),
    )
    if by_bytes:
        monkeypatch.setenv("ATOM_OFFLOAD_PP_SPLIT_BY_KV_BYTES", "1")
    else:
        monkeypatch.delenv("ATOM_OFFLOAD_PP_SPLIT_BY_KV_BYTES", raising=False)
    # NVFP4 K/V of 4 heads and an FP4 index key: 648 B/token a layer.
    stage_bytes = [648 * n for n in split]
    stage_bytes[-1] += 5280
    budgets = []
    for rank in range(4):
        cfg = SimpleNamespace(max_local_cpu_size=400.0)
        offcfg.scale_cpu_size_for_pp(cfg, _m31_pp4_config(rank))
        budgets.append(cfg.max_local_cpu_size)
    assert sum(budgets) == pytest.approx(1600.0)
    horizons = [b / n for b, n in zip(budgets, stage_bytes)]
    # What the tier holds: the shortest stage's horizon, against the budget's.
    held = min(horizons) / (sum(budgets) / sum(stage_bytes))
    if by_bytes:
        assert horizons == pytest.approx([horizons[0]] * 4)
        assert held == pytest.approx(1.0)
    else:
        assert held == pytest.approx(0.596 if split[-1] == 9 else 0.736, abs=1e-3)


# ---------------------------------------------------------------------------
# LMCache engine identity across DP replicas
# ---------------------------------------------------------------------------


def _dp_config(dp_rank: int, *, pp_size: int = 1, tp_size: int = 1, pp_rank: int = 0):
    return SimpleNamespace(
        pipeline_parallel_size=pp_size,
        tensor_parallel_size=tp_size,
        parallel_config=SimpleNamespace(
            data_parallel_rank=dp_rank,
            pipeline_parallel_rank=pp_rank,
        ),
    )


def test_engine_id_is_distinct_per_dp_replica():
    # --enable-dp-attention folds TP into DP, so every GPU becomes a replica
    # owning a private CPU/NVMe pool. One shared id makes all replicas bind the
    # same lookup socket, leaving every scheduler reading replica 0's hits.
    ids = [offcfg.lmcache_engine_id(_dp_config(rank)) for rank in range(8)]
    assert len(set(ids)) == 8


def test_engine_id_pairs_scheduler_and_workers_of_one_replica():
    # The scheduler's LookupClient and its workers' LookupServer derive the
    # same ipc path from this id, so it must not vary with PP or TP position.
    ids = [
        offcfg.lmcache_engine_id(_dp_config(3, pp_size=2, tp_size=4, pp_rank=pp))
        for pp in range(2)
    ]
    assert ids == ["atom-offload-dp3", "atom-offload-dp3"]


def test_engine_id_defaults_to_replica_zero():
    assert offcfg.lmcache_engine_id(_dp_config(0)) == "atom-offload-dp0"
    assert offcfg.lmcache_engine_id(SimpleNamespace()) == "atom-offload-dp0"


def _server_config(server_id, dp_rank: int = 0, **kw):
    cfg = _dp_config(dp_rank, **kw)
    cfg.parallel_config.server_instance_id = server_id
    return cfg


def test_engine_id_splits_servers_on_one_host_and_their_replicas():
    # One TP1 server per GPU: every one is DP rank 0 under one host directory.
    same = {
        offcfg.lmcache_engine_id(
            _server_config("a", 3, pp_size=2, tp_size=4, pp_rank=pp)
        )
        for pp in range(2)
    }
    assert same == {"atom-offload-a-dp3"}
    servers = [_server_config(str(gpu)) for gpu in range(8)]
    replicas = [_server_config("0", rank) for rank in range(1, 8)]
    ids = {offcfg.lmcache_engine_id(cfg) for cfg in servers + replicas}
    assert len(ids) == 15


def test_replica_world_size_counts_pp_and_tp_but_not_dp():
    # Worker ids index the replica-local PP x TP grid. Folding DP in would push
    # every replica but the first past lookup_server_worker_ids=[0], leaving
    # them with no lookup server at all.
    assert offcfg.lmcache_replica_world_size(_dp_config(5, pp_size=4, tp_size=8)) == 32
    assert offcfg.lmcache_replica_world_size(_dp_config(5)) == 1
    assert offcfg.lmcache_replica_world_size(SimpleNamespace()) == 1


def test_replica_world_size_reads_vllm_parallel_config():
    # On the plugin path `config` is a VllmConfig, which keeps the parallel
    # sizes under `parallel_config` and carries nothing at the top level.
    # Reading only the top level returned world=1 for a TP4 replica, so the
    # all-rank lookup_server_worker_ids=[0,1,2,3] went out of range and the
    # lookup client silently failed to build -- leaving the offload tier
    # written but never read.
    vllm_shaped = SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            tensor_parallel_size=4,
        )
    )
    assert offcfg.lmcache_replica_world_size(vllm_shaped) == 4

    vllm_shaped_pp = SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=2,
            tensor_parallel_size=4,
        )
    )
    assert offcfg.lmcache_replica_world_size(vllm_shaped_pp) == 8

    # A parallel_config that only carries ranks (ATOM's own shape) must not
    # shadow the top-level sizes.
    assert offcfg.lmcache_replica_world_size(_dp_config(5, pp_size=4, tp_size=8)) == 32


class _RecordingRunnerMgr:
    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    def call_func(self, name, *args, **kwargs):
        self.calls.append((name, args[0] if args else None))


class _RecordingPPTransport:
    def __init__(self) -> None:
        self.sent: list[object] = []

    def send_metadata(self, batch):
        self.sent.append(batch)


def _idle_meta_with_only_unpins() -> LMCacheOffloadMetadata:
    meta = LMCacheOffloadMetadata()
    meta.lookup_requests_in_step = ["7"]
    return meta


def _idle_engine(meta: LMCacheOffloadMetadata):
    connector = SimpleNamespace(
        is_offload=True,
        build_connector_meta=lambda: meta,
    )
    return SimpleNamespace(
        kv_transfer_enabled=True,
        scheduler=SimpleNamespace(
            kv_connector=connector,
            _publish_state_loads=lambda: None,
            _publish_state_stores=lambda: None,
        ),
        runner_mgr=_RecordingRunnerMgr(),
        pp_transport=_RecordingPPTransport(),
    )


def test_idle_offload_dispatch_delivers_unpin_only_metadata():
    # build_connector_meta drains the pending lookup ids as a side effect, so a
    # metadata carrying nothing but unpins is the only chance those ids get
    # released. Dropping it pins their CPU chunks until LMCache's watchdog
    # times them out 300s later.
    engine = _idle_engine(_idle_meta_with_only_unpins())
    EngineCore._dispatch_idle_offload_work(engine)

    assert [name for name, _ in engine.runner_mgr.calls] == [
        "process_kvconnector_output"
    ]
    assert engine.runner_mgr.calls[0][1].lookup_requests_in_step == ["7"]


def test_pp_connector_only_dispatch_delivers_unpin_only_metadata():
    engine = _idle_engine(LMCacheOffloadMetadata())
    batch = SimpleNamespace(connector_meta_output=_idle_meta_with_only_unpins())
    PPEngineCoreProc._dispatch_connector_only_batch(engine, batch)

    assert [name for name, _ in engine.runner_mgr.calls] == [
        "process_kvconnector_output"
    ]
    # Every stage pinned on lookup, so every stage has to hear the unpin.
    assert engine.pp_transport.sent == [batch]


def test_dispatch_skips_metadata_with_no_work_at_all():
    engine = _idle_engine(LMCacheOffloadMetadata())
    EngineCore._dispatch_idle_offload_work(engine)
    PPEngineCoreProc._dispatch_connector_only_batch(
        engine, SimpleNamespace(connector_meta_output=LMCacheOffloadMetadata())
    )

    assert engine.runner_mgr.calls == []
    assert engine.pp_transport.sent == []


def test_pp_head_shutdown_drain_publishes_no_state_work():
    published = []
    engine = _idle_engine(LMCacheOffloadMetadata())
    engine.scheduler._publish_state_loads = lambda: published.append("loads")
    engine.scheduler._publish_state_stores = lambda: published.append("stores")
    engine._dispatch_connector_only_batch = lambda batch: None

    PPEngineCoreProc._dispatch_idle_offload_work(engine, dispatch_new=False)
    assert published == []

    PPEngineCoreProc._dispatch_idle_offload_work(engine)
    assert published == ["loads", "stores"]


def test_multi_metadata_exposes_sub_meta_unpins():
    # The prefill node runs offload inside a `multi` connector, so the idle
    # dispatch only ever sees the wrapper. Without this aggregate it reads as
    # empty and the sub-meta's unpins are dropped.
    from atom.kv_transfer.disaggregation.multi.multi_connector import (
        MultiConnectorMetadata,
    )

    wrapper = MultiConnectorMetadata(
        metas=[SimpleNamespace(), _idle_meta_with_only_unpins()]
    )
    assert wrapper.requests == []
    assert wrapper.lookup_requests_in_step == ["7"]

    from atom.kv_transfer.disaggregation.types import connector_metadata_has_work

    assert connector_metadata_has_work(wrapper)
    assert not connector_metadata_has_work(
        MultiConnectorMetadata(metas=[LMCacheOffloadMetadata()])
    )


# ── kimi_k3: joint boundary, save stall, state channels ───────────────────


def _k3_scheduler() -> KimiK3OffloadScheduler:
    """Only the fields the K3 overrides touch; everything else is dense's."""
    s = KimiK3OffloadScheduler.__new__(KimiK3OffloadScheduler)
    s.chunk_size = 256
    s._save_inflight = {}
    s._save_tracker = {}
    s._save_rr_last = None
    s._pending_state_loads = []
    s._pending_state_stores = []
    s._pending_state_touches = []
    s._touch_generation = 0
    s._state_touch_verdicts = {}
    s._state_touches_unrefreshed = 0
    s._save_inflight_since = {}
    s._save_stalled = False
    s._warned_save_stalled = False
    s._state_indexed = set()
    s._state_index_failed = set()
    s._active_load_operations = {}
    s._do_save = True
    s._max_pending_saves = None
    s._max_pending_state_stores = 4
    return s


def _built_k3(monkeypatch, cls=KimiK3OffloadScheduler, *, layout="kimi_k3", extra=None):
    """`cls` through its own `__init__` at PP8, over a stubbed dense transport."""

    def dense_init(self, config):
        self._early_release = bool(self._supports_early_block_release)
        self._save_inflight = {}

    monkeypatch.setattr(DenseOffloadScheduler, "__init__", dense_init)
    monkeypatch.setattr(offcfg, "select_offload_layout", lambda _config: layout)
    kvc = {} if extra is None else {"kv_connector_extra_config": extra}
    return cls(SimpleNamespace(kv_transfer_config=kvc, pipeline_parallel_size=8))


def test_only_k3_scales_the_default_pending_saves_with_pp(monkeypatch):
    monkeypatch.delenv("OFFLOAD_MAX_PENDING_SAVES", raising=False)
    monkeypatch.setenv("OFFLOAD_COPY_WORKERS", "1")
    assert _built_k3(monkeypatch).max_pending_saves == 16
    qwen = _built_k3(monkeypatch, QwenOffloadScheduler, layout="qwen")
    assert qwen.max_pending_saves == 2


@pytest.mark.parametrize(
    "env, extra, want",
    [(None, None, 16), ("5", None, 5), ("5", {"max_pending_saves": 3}, 3)],
)
def test_the_state_leg_keeps_its_bound(monkeypatch, env, extra, want):
    """16 at PP8 with one copy worker, else the operator's bound, through the shell."""
    from atom.kv_transfer.offload.connector import (
        LMCacheOffloadConnectorScheduler as Shell,
    )

    monkeypatch.setenv("OFFLOAD_COPY_WORKERS", "1")
    if env is None:
        monkeypatch.delenv("OFFLOAD_MAX_PENDING_SAVES", raising=False)
    else:
        monkeypatch.setenv("OFFLOAD_MAX_PENDING_SAVES", env)
    shell = Shell.__new__(Shell)
    shell._impl = _built_k3(monkeypatch, extra=extra)
    scheduler = object.__new__(Scheduler)
    scheduler.kv_connector = shell
    assert shell.max_pending_saves == want
    assert scheduler._state_store_pending_cap() == want


def _pp2_stage_tier(monkeypatch, cls, layout, stage, spec):
    """`cls`'s worker tier for one stage of a PP2 x TP2 run, at TP rank 0."""
    import torch

    from atom.kv_transfer.offload.hybrid.kimi_k3 import connector as k3_connector

    monkeypatch.setattr(offcfg, "select_offload_layout", lambda _config: layout)
    monkeypatch.setattr(offcfg, "build_lmcache_config", lambda _kvc: None)
    monkeypatch.setattr(
        offcfg, "build_lmcache_metadata", lambda *_: SimpleNamespace(model_name="m")
    )
    monkeypatch.setattr(k3_connector, "StagedTransfer", lambda *_a, **_k: None)
    monkeypatch.setitem(
        sys.modules,
        "aiter.dist.parallel_state",
        SimpleNamespace(
            get_tp_group=lambda: SimpleNamespace(world_size=2, rank_in_group=0)
        ),
    )
    image = spec.image_bytes if spec else 1 << 20
    backend = SimpleNamespace(
        model_runner=SimpleNamespace(
            state_runtime=SimpleNamespace(checkpoint_spec=spec)
        ),
        state_entry_views=lambda _slot: [torch.empty(image, dtype=torch.uint8)],
        page_unit_views=lambda *_: [],
    )
    worker = cls.__new__(cls)
    worker._config = SimpleNamespace(
        kv_transfer_config={},
        pipeline_parallel_size=2,
        parallel_config=SimpleNamespace(pipeline_parallel_rank=stage),
    )
    worker._engine = SimpleNamespace(
        gpu_connector=SimpleNamespace(
            device="cpu", release_gpu_staging_after_transfer=False
        ),
        storage_manager=None,
    )
    worker._state_tier = None
    worker._build_state_tier(SimpleNamespace(state_backend=backend))
    return worker._state_tier


def test_pp_stages_build_k3_tiers_that_key_apart_and_match_the_engine_cap(
    monkeypatch,
):
    """The 2 MiB and 1 MiB stages pool 2 GiB over a 3 MiB joint image, so both
    keep 682 images, the cap the engine's index mirrors for the same spec."""
    from atom.model_engine.state_offload import state_tier_cpu_entries

    monkeypatch.setenv("OFFLOAD_STATE_CPU_SIZE", "1")
    tiers = []
    for stage, image in ((0, 2 << 20), (1, 1 << 20)):
        # what each stage's checkpoint spec gives the tier
        spec = SimpleNamespace(
            layout_id="pp2-joint:tier-test",
            image_bytes=image,
            pipeline_op_bytes=3 << 20,
        )
        tier = _pp2_stage_tier(
            monkeypatch, KimiK3OffloadConnector, "kimi_k3", stage, spec
        )
        tiers.append(tier)
        assert tier.codec._max_entries == state_tier_cpu_entries(
            spec, SimpleNamespace(pipeline_parallel_size=2)
        )
    for tier in tiers:
        tier.shutdown()
    assert [t.codec._max_entries for t in tiers] == [682, 682]
    # Stage 1's TP rank 0 is worker 2 of 4, not stage 0's worker 0.
    assert [(t.codec._worker_id, t.codec._world_size) for t in tiers] == [
        (0, 4),
        (2, 4),
    ]


def test_a_qwen_pp_worker_logs_the_pipeline_refusal(monkeypatch, caplog):
    with caplog.at_level(logging.INFO, logger="atom"):
        tier = _pp2_stage_tier(monkeypatch, QwenOffloadConnector, "qwen", 0, None)
    assert tier is None
    assert "layout 'qwen' keeps no state tier at pipeline_parallel_size=2" in (
        caplog.text
    )
    assert "layout id" not in caplog.text


def _k3_seq(*, hbm: int, joint: int = 0, kv: int = 0, claimed: int = 0):
    return SimpleNamespace(
        id=1,
        has_per_req_cache=True,
        num_cached_tokens=hbm,
        offload_joint=OffloadJointRecord(
            boundary_tokens=joint,
            kv_tokens=kv,
            claim_tokens=claimed,
        ),
    )


def test_bounded_saves_are_shared_round_robin_not_head_first():
    """With a bounded ``_may_emit_save`` (an operator's cap on saves), the
    save scan must rotate over ``_save_tracker`` so a long multi-chunk request
    at the insertion-ordered head cannot re-win the freed slot every step and
    starve later requests -- whose blocks stay pinned by ``should_defer_free``
    until their save drains. Without the round-robin cursor the emission order
    would be [100, 100, 100]; with it, each request gets a turn."""

    class _Cap1(DenseOffloadScheduler):
        def _may_emit_save(self):  # one save outstanding at a time
            return len(self._save_inflight) < 1

        def _track_save_statistics(self, *a, **k):
            pass

    s = _Cap1.__new__(_Cap1)
    s.chunk_size = 256
    s.block_size = 256
    s._do_save = True
    s._do_load = False
    s._lookup_client = None
    s._reqs_need_recv = {}
    s._lookup_in_step = []
    s._save_tracker = {}
    s._save_inflight = {}
    s._save_previous_frontier = {}
    s._save_previous_owner = {}
    s._save_retry_blocked = {}
    s._save_nonce = 0
    s._save_rr_last = None

    seqs = {}
    for i in range(3):
        sid = str(100 + i)
        seq = SimpleNamespace(
            id=100 + i,
            num_prompt_tokens=4096,
            token_ids=list(range(4096)),
            num_cached_tokens=0,
            block_table=list(range(16)),
        )
        s._save_tracker[sid] = [seq, 0]
        seqs[sid] = seq

    emitted = []
    for _ in range(3):
        for seq in seqs.values():  # every request computes one more chunk
            seq.num_cached_tokens += 256
        meta = s.build_connector_meta()
        saves = [r for r in meta.requests if r.save_spec is not None]
        assert len(saves) == 1  # the cap admits exactly one per step
        emitted.append(str(saves[0].req_id))
        s._save_inflight.clear()  # that save completes, freeing the one slot

    assert emitted == ["100", "101", "102"]


def test_layout_selection_picks_kimi_k3_for_a_kda_config():
    """K3's paged KV is ordinary dense MLA, so the layout cannot be read off
    the KV shape -- the KDA state is what makes it its own family."""
    cfg = with_min_load(
        SimpleNamespace(
            hf_config=SimpleNamespace(model_type="kimi_linear"), kv_transfer_config={}
        )
    )
    assert offcfg.select_offload_layout(cfg) == "kimi_k3"


@pytest.mark.parametrize(
    "seq,reason",
    [
        (_k3_seq(hbm=512, joint=0), "per_req_cache_state_boundary"),
        (_k3_seq(hbm=512, joint=256), "per_req_cache_state_boundary"),
        (_k3_seq(hbm=300, joint=1024), "joint_unaligned_hbm_prefill"),
        (_k3_seq(hbm=512, joint=9000), "joint_boundary_above_lookup"),
    ],
)
def test_a_hybrid_load_is_refused_unless_both_legs_reach_one_boundary(seq, reason):
    """A hybrid's state is the compressed history of exactly `[0, hbm)`. Every
    refusal here is a case where raising the KV-loaded length would have the
    forward skip tokens the recurrence never saw -- wrong output, no
    exception."""
    ls = SimpleNamespace(lmcache_cached_tokens=8192)
    ok, got, *_ = _k3_scheduler()._decide_load_after_alloc(seq, ls)
    assert ok is False
    assert got == reason


def test_a_joint_load_clamps_the_kv_leg_to_the_covering_chunk():
    """The two grids do not line up: the boundary is a hash-block position, the
    KV leg moves whole chunks. The leg is aimed at the chunk that covers it."""
    seq = _k3_seq(hbm=512, joint=1000, kv=1024)
    ls = SimpleNamespace(lmcache_cached_tokens=8192)
    ok, reason, hbm, lmc, need, _ = _k3_scheduler()._decide_load_after_alloc(seq, ls)
    assert (ok, reason) == (True, "joint_state_and_kv")
    assert (hbm, lmc, need) == (512, 1024, 512)
    assert ls.lmcache_cached_tokens == 1024


def test_the_kv_leg_starts_where_the_claim_ended_not_where_the_hit_did():
    """`allocate` claims every block the prefix walk matched, which is past the
    gated hit. Starting the transfer at the hit would fetch back what the pool
    already holds, and land a second copy of it in HBM."""
    seq = _k3_seq(hbm=0, joint=5120, kv=5120, claimed=4096)
    ls = SimpleNamespace(hbm_cached_tokens=0, lmcache_cached_tokens=7168)
    ok, reason, start, lmc, need, _ = _k3_scheduler()._decide_load_after_alloc(seq, ls)
    assert (ok, reason) == (True, "joint_state_and_kv")
    assert (start, lmc, need) == (4096, 5120, 1024)
    # Both ends land on the spec: the worker reads the pair, and a start left
    # at the value the lookup recorded fetches from token 0 every time.
    assert ls.hbm_cached_tokens == 4096
    assert ls.lmcache_cached_tokens == 5120


def test_without_a_widened_claim_the_leg_still_starts_at_the_hit():
    seq = _k3_seq(hbm=512, joint=1024, kv=1024)
    ls = SimpleNamespace(hbm_cached_tokens=0, lmcache_cached_tokens=8192)
    ok, _, start, _, need, _ = _k3_scheduler()._decide_load_after_alloc(seq, ls)
    assert (ok, start, need) == (True, 512, 512)
    assert ls.hbm_cached_tokens == 512


def test_a_boundary_already_fully_resident_emits_no_kv_leg():
    """Unreachable while `_gated_hit` returns the rightmost rung, but a state
    leg paired with an empty KV leg must not be emitted silently."""
    seq = _k3_seq(hbm=0, joint=4096, kv=4096, claimed=4096)
    ls = SimpleNamespace(hbm_cached_tokens=0, lmcache_cached_tokens=7168)
    ok, reason, *_ = _k3_scheduler()._decide_load_after_alloc(seq, ls)
    assert (ok, reason) == (False, "joint_kv_already_resident")


def test_the_claim_stops_at_the_boundary_when_the_chunk_overshoots_it():
    """chunk != hash_block_size aims the transfer past the state boundary. The
    claim must not follow it there: the forward would start inside a range the
    recurrence never saw, and nothing raises."""
    sched = _k3_scheduler()
    sched.chunk_size = 256
    # boundary 5120 (a hash-block position), covering chunk ends at 5376
    seq = _k3_seq(hbm=0, joint=5120, kv=5376, claimed=4096)
    assert sched._claim_after_load(seq, 4096, 5376) == 5120


def test_a_layout_whose_claim_and_transfer_share_a_boundary_claims_the_end():
    """The base seam: claim as far as the transfer reached, never below HBM.

    Correct for every layout that aims its claim and its transfer at the same
    place, which is dense and dsv4. A layout that aims them apart overrides it;
    the seam exists because getting it wrong is silent -- the request simply
    starts further along than its state supports.
    """
    from atom.kv_transfer.offload.dense.connector import DenseOffloadScheduler

    sched = object.__new__(DenseOffloadScheduler)
    seq = SimpleNamespace(id=1)
    assert sched._claim_after_load(seq, 4096, 8192) == 8192
    # Never below the HBM floor, whatever the transfer reported.
    assert sched._claim_after_load(seq, 4096, 0) == 4096


def test_the_claim_never_exceeds_the_state_boundary():
    """Overshooting the transfer is one wasted chunk; overshooting the *claim*
    would have the forward skip tokens the state does not cover."""
    sched = _k3_scheduler()
    seq = _k3_seq(hbm=512, joint=1000, kv=1024)
    assert sched._claim_after_load(seq, 512, 1024) == 1000
    # No joint boundary: dense's own answer.
    assert sched._claim_after_load(_k3_seq(hbm=512), 512, 1024) == 1024


def test_a_stalled_save_releases_blocks_it_never_handed_out(monkeypatch):
    """The deadlock this exists for: with the backend stopped, holding blocks
    for a save nobody is reading turns a stopped backend into a stopped
    engine. A save already handed out still holds -- something is reading it."""
    s = _k3_scheduler()
    seq = SimpleNamespace(id=7)
    s._save_inflight["9"] = object()  # a different request, stuck
    s._save_tracker["7"] = [seq, 0]
    monkeypatch.setattr(
        KimiK3OffloadScheduler, "_has_pending_save", lambda self, q: True
    )
    s._refresh_save_stall()
    assert s._save_stalled is False

    # Age the outstanding save rather than the process clock: `time.monotonic`
    # is the stdlib's, and patching it reaches every other test in the run.
    s._save_inflight_since[s._save_inflight["9"]] -= 2 * save_stall_seconds()
    s._refresh_save_stall()
    assert s._save_stalled is True
    # Never handed out -> the blocks may go free. `should_defer_free` is a pure
    # query now: it answers False but does NOT drop the tracker (probed by
    # `_is_preemptable`, so it must not mutate). It can be asked twice, safely.
    assert s.should_defer_free(seq) is False
    assert s.should_defer_free(seq) is False
    assert "7" in s._save_tracker
    # The scheduler drops the tracker at the actual free, via the mutator half.
    s.release_stalled_save(seq)
    assert "7" not in s._save_tracker
    # Idempotent: dropping an already-dropped save is a no-op.
    s.release_stalled_save(seq)
    # Handed out -> still held, whatever the stall says, and never dropped.
    handed_out = SimpleNamespace(id=9)
    assert s.should_defer_free(handed_out) is True
    s.release_stalled_save(handed_out)
    assert "9" in s._save_inflight


def test_dsv4_abandon_save_drops_page_set_sidecar_and_tracker():
    """A DSV4 save the backend never reported must be droppable in full.

    `_reconcile_stalled_deferred_saves` frees the blocks and calls
    `abandon_save(sid)` with only the raw request id. DSV4 tracks a *set* of
    page save operations plus a SLOT sidecar (dense tracks one save per
    request), so the dense single-pop would strand the rest: `has_pending_work`
    would never clear and the engine would busy-loop with every GPU idle -- the
    DSV4 twin of the dense stall. Before this method DSV4 had no `abandon_save`
    at all, so the shell's guarded forward silently no-op'd and nothing was
    dropped. Prove every channel clears and the pending gauge does not leak.
    """
    sched = _scheduler()
    sid = "7"
    op_a = SaveOperationId(7, 0)
    op_b = SaveOperationId(7, 1)  # shared by the page set and the sidecar
    sched._save_inflight[sid] = {op_a, op_b}
    sched._sidecar_save_inflight[sid] = (op_b, 8, 0x1234)
    sched._save_tracker[sid] = [SimpleNamespace(id=7), 0]
    sched._track_save_statistics(op_a, 16)
    sched._track_save_statistics(op_b, 24)
    assert sched.has_pending_work() is True

    sched.abandon_save(sid)

    assert sid not in sched._save_inflight
    assert sid not in sched._sidecar_save_inflight
    assert sid not in sched._save_tracker
    # Cancelled, not finished: the bytes never persisted, so neither the request
    # count nor the inflight-token gauge may bump.
    assert sched.get_statistics()["save_requests"] == 0
    assert sched.get_statistics()["saves_pending"] == 0
    assert sched.has_pending_work() is False
    # Idempotent: abandoning an already-dropped save is a no-op.
    sched.abandon_save(sid)
    assert sched.has_pending_work() is False


def test_dsv4_release_stalled_save_is_a_declared_no_op():
    """DSV4's `should_defer_free` has no stall escape, so a request with a
    pending save always defers and `release_stalled_save` has nothing to drop.
    It exists (not inherited, not guarded away) so the abstract lifecycle
    contract is satisfied and the shell can forward it unconditionally."""
    sched = _scheduler()
    seq = SimpleNamespace(id=7)
    sched._save_tracker["7"] = [seq, 0]
    sched.release_stalled_save(seq)
    # A no-op: it must not touch tracker state the way K3's override does.
    assert "7" in sched._save_tracker


def test_state_loads_are_drained_into_the_metadata_exactly_once(monkeypatch):
    """A second submission would write the same entry into a group the first
    transfer is already filling."""
    s = _k3_scheduler()
    monkeypatch.setattr(
        DenseOffloadScheduler,
        "build_connector_meta",
        lambda self: LMCacheOffloadMetadata(),
    )
    assert s.enqueue_state_loads([]) is False
    assert s.enqueue_state_loads([("1", 111, 0)]) is True

    assert s.build_connector_meta().state_loads == [("1", 111, 0)]
    assert s.build_connector_meta().state_loads == []


def test_the_two_state_channels_are_routed_and_drained():
    """The tier reports over the generic completion channel rather than extra
    `KVConnectorOutput` fields, so TP quorum is the aggregator's job. Failure
    is its own channel value, not a missing report: quorum over
    `indexed | failed` is failure-dominant, so a partial store resolves in the
    same step instead of pinning the key forever."""
    s = _k3_scheduler()
    for channel, op, ok in (
        (STATE_INDEX_CHANNEL, 111, True),
        (STATE_INDEX_CHANNEL, 222, False),
    ):
        assert s.connector_completion(
            SimpleNamespace(channel=channel, operation_id=op, succeeded=ok)
        )

    indexed, failed = s.take_state_reports()
    assert (indexed, failed) == ({111}, {222})
    assert s.take_state_reports() == (set(), set())


@pytest.mark.parametrize("uncapped", [None, "1"])
def test_k3_on_lmcache_caps_its_kv_saves_at_the_state_stores_bound(
    monkeypatch, uncapped
):
    """LMCache's K3 tier keeps its KV-save cap (16 at PP8) whatever
    ATOM_STORE_UNCAPPED_SAVES says (a Mooncake Store switch), and the stall
    gate holds below it; an early-release layout and an operator's cap too."""
    monkeypatch.delenv("OFFLOAD_MAX_PENDING_SAVES", raising=False)
    monkeypatch.setenv("OFFLOAD_COPY_WORKERS", "1")
    if uncapped is None:
        monkeypatch.delenv("ATOM_STORE_UNCAPPED_SAVES", raising=False)
    else:
        monkeypatch.setenv("ATOM_STORE_UNCAPPED_SAVES", uncapped)
    s = _built_k3(monkeypatch)
    assert s._max_pending_saves == 16 == s.max_pending_saves
    s._save_inflight = dict.fromkeys(map(str, range(15)))
    assert s._may_emit_save() is True
    s._save_stalled = True
    assert s._may_emit_save() is False
    s._save_stalled = False
    s._save_inflight["15"] = None
    assert s._may_emit_save() is False

    class EarlyRelease(KimiK3OffloadScheduler):
        _supports_early_block_release = True

    s = _built_k3(monkeypatch, EarlyRelease)
    s._save_inflight = dict.fromkeys(map(str, range(15)))
    assert s._may_emit_save() is True
    s._save_inflight["15"] = None
    assert s._may_emit_save() is False

    s = _built_k3(monkeypatch, extra={"max_pending_saves": 2})
    s._save_inflight = {"1": None}
    assert s._may_emit_save() is True
    s._save_inflight["2"] = None
    assert s._may_emit_save() is False
    monkeypatch.setenv("OFFLOAD_MAX_PENDING_SAVES", "3")
    s = _built_k3(monkeypatch)
    s._save_inflight = dict.fromkeys(map(str, range(3)))
    assert s._may_emit_save() is False


# ── the state key: build safety and namespace separation ──────────────────


class _FakeStorage:
    """The two `storage_manager` calls the codec makes, over a plain dict."""

    def __init__(self) -> None:
        self.objects: dict = {}

    def batched_put(self, keys, objs) -> None:
        for k, o in zip(keys, objs, strict=True):
            self.objects[k] = o

    def get(self, key):
        return self.objects.get(key)

    def contains(self, key):
        return key in self.objects


@pytest.fixture
def lmcache_key(monkeypatch):
    """`CacheEngineKey` alone -- the whole `lmcache` stub is more than these need.

    A dataclass rather than a stub with identity semantics: the tests below are
    about two keys being equal or not, which is exactly what the real class
    answers by value.
    """
    import dataclasses

    @dataclasses.dataclass(frozen=True)
    class CacheEngineKey:
        model_name: str
        world_size: int
        worker_id: int
        chunk_hash: int
        dtype: object

    utils_module = types.ModuleType("lmcache.utils")
    utils_module.CacheEngineKey = CacheEngineKey
    lmcache_module = types.ModuleType("lmcache")
    lmcache_module.__path__ = []
    lmcache_module.utils = utils_module
    monkeypatch.setitem(sys.modules, "lmcache", lmcache_module)
    monkeypatch.setitem(sys.modules, "lmcache.utils", utils_module)
    return CacheEngineKey


def _codec(layout_id: str, storage=None):
    from atom.kv_transfer.offload.hybrid.kimi_k3.state_object import StateByteCodec

    codec = StateByteCodec(
        backend=None,
        staged=None,
        entry_bytes=1024,
        model_name="k3",
        world_size=8,
        worker_id=0,
        layout_id=layout_id,
    )
    codec.bind_storage_manager(storage if storage is not None else _FakeStorage())
    return codec


def test_the_same_hash_under_a_different_layout_is_a_different_key(lmcache_key):
    """A build that changed the state geometry must not read another's images.

    The failure this prevents is silent: same size, different order or meaning,
    unpacked over a request's live state with nothing raised anywhere.
    """
    a = _codec("layers=69;spec=1;tp=8")
    b = _codec("layers=69;spec=2;tp=8")  # one speculated token more
    assert a.key(12345) != b.key(12345)
    # And the layout alone does not collapse distinct hashes.
    assert a.key(12345) != a.key(12346)


def test_the_key_survives_a_process_restart(lmcache_key):
    """`hash()` of a str is salted per process, so using it would orphan every
    entry the previous run wrote -- a cache that silently starts cold."""
    assert _codec("L").key(7) == _codec("L").key(7)


def test_completed_save_generation_does_not_age_its_successor():
    s = _k3_scheduler()
    op = SaveOperationId(9, 1)
    s._save_inflight = {"9": op}
    s._refresh_save_stall()
    s._save_inflight_since[op] -= 1000
    # No intervening idle metadata build: the same request has a new save.
    new_op = SaveOperationId(9, 2)
    s._save_inflight["9"] = new_op
    s._refresh_save_stall()
    assert not s._save_stalled
    assert set(s._save_inflight_since) == {new_op}


def test_state_budget_evicts_cold_state_without_removing_kv(lmcache_key, monkeypatch):
    storage = _FakeStorage()
    storage.remove = lambda key: storage.objects.pop(key, None)
    codec = _codec("L", storage)
    codec._max_entries = 2
    codec._backend = SimpleNamespace(state_entry_views=lambda slot: [])
    codec._staged = SimpleNamespace(unpack=lambda obj, views: None)
    storage.objects["KV"] = object()

    def put(h, units, callback):
        storage.objects[codec.key(h)] = SimpleNamespace(
            get_size=lambda: 1024, ref_count_down=lambda: None
        )
        return True

    monkeypatch.setattr(codec, "_put", put)
    assert codec.put(1, [])
    assert codec.put(2, [])
    assert codec.get(1, 0)  # Keep the recently loaded checkpoint.
    assert codec.put(3, [])
    assert set(storage.objects) == {"KV", codec.key(1), codec.key(3)}
    assert len(codec._cache_keys) == 2
    assert codec.put(3, [])  # Re-store does not evict an unrelated state.
    assert set(storage.objects) == {"KV", codec.key(1), codec.key(3)}


def test_a_state_key_cannot_collide_with_a_kv_chunk_key(lmcache_key):
    """Since one pool holds both (Phase 3a), the key is the only separation.

    `CacheEngineKey` has no field saying what an entry is: KV keys carry
    `ChunkedTokenDatabase`'s chunk hash and state keys ATOM's block hash, both
    plain integers. Folding the layout in is what makes them disjoint -- no KV
    key can carry a K3 layout id -- rather than merely unlikely to coincide.
    """
    codec = _codec("kimi_k3;layers=69")
    # A KV chunk key is the raw hash; the state key for the same hash is not.
    assert codec.key(999).chunk_hash != 999


def test_a_hit_of_the_wrong_size_is_a_miss_not_garbage(lmcache_key, caplog):
    """Unreachable while the layout is in the key, which is the point.

    A hit of the wrong size means two things collided in the shared pool, and
    unpacking it would write another entry's bytes over a request's live state.
    """
    import logging

    storage = _FakeStorage()
    codec = _codec("L", storage)
    released = []
    storage.objects[codec.key(5)] = SimpleNamespace(
        get_size=lambda: 64,  # not the 1024 entry_bytes
        ref_count_down=lambda: released.append(True),
    )

    with caplog.at_level(logging.WARNING, logger="atom"):
        assert codec.get(5, 0) is False
    assert released == [True], "the misfit object's reference must be discharged"
    assert codec._misfit_reads == 1
    assert any("expected 1024" in r.getMessage() for r in caplog.records)


def test_an_object_that_will_not_report_its_size_is_still_loaded():
    """None means "cannot check", never "size 0". Refusing what we cannot
    measure would turn an unknown into a guaranteed miss."""
    from atom.kv_transfer.offload.hybrid.kimi_k3.state_object import StateByteCodec

    assert StateByteCodec._object_bytes(SimpleNamespace()) is None
    assert StateByteCodec._object_bytes(SimpleNamespace(get_size=lambda: 32)) == 32


def test_state_stores_are_drained_into_the_metadata_exactly_once(monkeypatch):
    """A second submission would store the same image twice, and the second
    report would unpin a record the first already released."""
    s = _k3_scheduler()
    monkeypatch.setattr(
        DenseOffloadScheduler,
        "build_connector_meta",
        lambda self: LMCacheOffloadMetadata(),
    )
    assert s.enqueue_state_stores([]) is False
    assert s.enqueue_state_stores([(111, (1, 2, 3))]) is True

    assert s.build_connector_meta().state_stores == [(111, (1, 2, 3))]
    assert s.build_connector_meta().state_stores == []


def test_a_step_whose_only_work_is_a_state_store_reaches_the_worker():
    """Same shape as the `state_loads` bug: a store carries no `LMCacheReqMeta`,
    so a work test that only counts requests drops the step -- and here the cost
    is 127 blocks pinned against a report nobody was asked to produce."""
    from atom.kv_transfer.disaggregation.types import connector_metadata_has_work

    meta = LMCacheOffloadMetadata()
    meta.state_stores = [(111, (1, 2))]
    assert connector_metadata_has_work(meta)


def test_a_step_whose_only_work_is_a_state_touch_reaches_the_worker():
    meta = LMCacheOffloadMetadata()
    meta.state_touches = [StateTouchId(7, 0)]
    assert connector_metadata_has_work(meta)


# ── the delegating shells must expose everything their driver reads ────────
#
# There are two forwarding axes, not one, and every round of review has found
# the same defect on whichever axis the last patch did not cover: the scheduler
# reads members off `self.kv_connector` (the scheduler-side shell), the worker
# reads members off `connector` (the worker-side shell), and BOTH axes have a
# plain `LMCacheOffloadConnector*` shell AND a `Multi*` composite. A member
# added to an `_impl` but not hand-forwarded on one of these four classes is a
# silent fallthrough -- `close` (worker shells), `save_abandon_timeout_s` /
# `release_stalled_save` / `get_statistics` (the multi scheduler composite) are
# the most recent instances. The two sweeps below iterate both shells on each
# axis so a fifth instance fails a test instead of shipping.


def _shell_exposes(cls, name: str) -> bool:
    """Whether `name` resolves on `cls`, counting attributes the constructor
    sets on the instance (`self.<name> = ...`).

    `hasattr(cls, name)` alone is not enough: `is_offload` / `is_producer` are
    class attributes on the `LMCacheOffload*` shells but instance attributes on
    the `Multi*` composites (assigned in `__init__` from the sub-connectors), so
    a class-level `hasattr` would false-flag them as missing on the composite.
    Parse the class source for `self.<name> =` to cover that case without
    constructing the class (which needs a live config and a worker build).
    """
    import inspect
    import re

    if hasattr(cls, name):
        return True
    try:
        src = inspect.getsource(cls)
    except (OSError, TypeError):
        return False
    return bool(re.search(rf"\bself\.{re.escape(name)}\s*=", src))


def test_every_member_the_scheduler_reads_is_reachable_through_the_shell():
    """The shell forwards by hand, so a new method is a silent no-op until
    someone remembers to add it here too.

    `Scheduler` holds the SHELL in `self.kv_connector`, never the
    implementation. Most of those reads are `getattr(..., default)`, which does
    not raise on a missing member -- it takes the default, forever. That is how
    `enqueue_state_stores` refused every state store from the day it was
    written: the method existed on `KimiK3OffloadScheduler`, the probe ran
    against the shell, and the store path took its "nothing will carry these"
    branch on every pass with one warning line to show for it.

    So sweep for it. This reads the scheduler's source rather than a
    hand-kept list, because a hand-kept list is the same failure one level up.
    """
    import inspect
    import re

    import atom.model_engine.scheduler as sched_mod
    from atom.kv_transfer.disaggregation.multi.multi_connector import (
        MultiConnectorScheduler,
    )
    from atom.kv_transfer.offload.connector import LMCacheOffloadConnectorScheduler

    src = inspect.getsource(sched_mod)

    # The Scheduler reads the shell two ways: directly (`self.kv_connector.x`)
    # and through a local alias it hoists first (`conn = self.kv_connector; ...
    # getattr(conn, "x")`). A scan that only matched `self.kv_connector` would
    # silently drop every aliased read -- which is exactly how `max_pending_saves`
    # escaped coverage before: `_state_store_pending_cap` reads it off a `conn`
    # alias. So collect the alias names too -- any `<name> = self.kv_connector`
    # that binds the connector itself, not a `.method()` result (those end in a
    # call, so the `\s*$` anchor excludes them) -- and sweep reads through each.
    readers = [r"self\.kv_connector"]
    readers += [
        re.escape(a)
        for a in re.findall(
            r"^\s*([A-Za-z_]\w*)\s*=\s*self\.kv_connector\s*$", src, re.MULTILINE
        )
    ]
    probed: set[str] = set()
    for r in readers:
        probed |= set(re.findall(rf'getattr\(\s*{r},\s*"([a-z_]+)"', src))
        probed |= set(re.findall(rf"{r}\.([a-z_]+)\(", src))
        probed |= set(re.findall(rf"{r}\.([a-z_]+)\b", src))
    # `_connector_flag(name)` is the same read one indirection along.
    probed |= set(re.findall(r'_connector_flag\(\s*"([a-z_]+)"', src))
    # `_impl` and `_state_tier_sub` are internal delegation helpers, not members
    # of the forwarded face every shell must expose: `_impl` is the shell's own
    # wrapped connector, and `_state_tier_sub` is the `multi` composite's private
    # route to the state-tier sub, read only when the public `max_pending_saves`
    # is None (so never on the plain shell, which always answers it).
    probed.discard("_impl")
    probed.discard("_state_tier_sub")
    assert probed, "the scan found nothing -- it has stopped matching the source"

    # A regex sweep degrades silently: hoist one `getattr(self.kv_connector,
    # "x")` into a local alias and that read simply stops matching, shrinking
    # `probed` without emptying it, so `assert probed` above still passes and
    # `x` is quietly no longer covered. Anchor on members we know are read
    # through the shell today -- the past incidents plus the flags -- so a
    # rewrite that hides one of them fails here loudly instead of vacuously.
    # Each name below is currently matched by one of the four patterns; if the
    # scheduler stops reading it (a real removal), delete it from this set in
    # the same change, deliberately.
    must_be_seen = {
        "should_defer_free",
        "can_partially_deallocate_state",
        "abandon_save",
        "save_abandon_timeout_s",
        "release_stalled_save",
        "request_finished",
        "build_connector_meta",
        "process_completions",
        "enqueue_state_stores",
        "take_state_reports",
        "take_state_source_releases",
        "is_offload",
        # Read through the `conn` alias in `_state_store_pending_cap`; only the
        # alias-aware sweep above sees it, so anchor it so a regression to a
        # `self.kv_connector`-only scan fails here loudly.
        "max_pending_saves",
        # Without this read the send's claim never clears and a producer's
        # blocks are parked forever.
        "send_finished",
        # A lazy tier is asked only past the HBM hit, which admission probes
        # first only when this reads True.
        "needs_hbm_probe_before_lookup",
    }
    lost = sorted(must_be_seen - probed)
    assert not lost, (
        "the scan no longer sees these known reads -- the scheduler now reaches "
        f"them in a form the regex does not match, so coverage silently dropped: "
        f"{lost}. Update the patterns (or this anchor set) intentionally."
    )

    # Both scheduler-side shells must expose every probed member: the plain
    # `LMCacheOffloadConnectorScheduler` AND the `MultiConnectorScheduler`
    # composite the engine holds under `kv_transfer_config: multi`. The
    # composite's misses are the same silent default -- `Scheduler` reads it off
    # `self.kv_connector`, which under `multi` IS the composite.
    #
    # `max_pending_saves` is the one deliberate exception. The plain shell
    # answers it as a public property; the composite bounds nothing of its own
    # and routes the read through its state-tier sub (`_state_tier_sub`), so it
    # does not expose the member directly. That routing is intentional -- it is
    # listed here. Anything ELSE the composite fails to expose is NOT routed and
    # lands as a failure below, forcing a deliberate decision rather than a
    # silent default; add it here only with the routing that covers it.
    # Retention hooks are mandatory on both shells. Offload's send_finished
    # explicitly does nothing, since it has no P/D send claim to retire.
    multi_routes_via_sub: set[str] = {"max_pending_saves"}
    for shell in (LMCacheOffloadConnectorScheduler, MultiConnectorScheduler):
        allow = multi_routes_via_sub if shell is MultiConnectorScheduler else set()
        missing = sorted(
            n for n in probed if n not in allow and not _shell_exposes(shell, n)
        )
        assert not missing, (
            f"Scheduler reads these off `kv_connector`, but {shell.__name__} does "
            f"not expose them, so each silently takes its default: {missing}"
        )


def test_every_member_the_worker_reads_is_reachable_through_the_shell():
    """The worker forwarding axis, swept the same way as the scheduler axis.

    `ModelRunner` / `forward_context` hold the WORKER shell in `connector`, and
    read members off it by hand exactly as the scheduler does off
    `self.kv_connector`. This axis has its own two shells --
    `LMCacheOffloadConnector` and the `MultiConnector` composite -- and the same
    silent-fallthrough failure: `close` was added to every `_impl` and to the
    scheduler shell but not to either worker shell, so `getattr(connector,
    "close", None)` resolved to None and worker teardown never ran (use-after-
    free on the KV pool at `destroy_dist_env`, or the interpreter-shutdown hang
    `close` exists to prevent). Read the driver's source, not a hand-kept list,
    for the same reason the scheduler sweep does.
    """
    import pathlib
    import re

    import atom
    from atom.kv_transfer.disaggregation.multi.multi_connector import MultiConnector
    from atom.kv_transfer.offload.connector import LMCacheOffloadConnector

    # Read the driver sources off disk rather than importing them.
    # `model_runner` imports aiter at module load, which is absent on the
    # non-GPU CI runner -- importing it here would turn this sweep into a
    # collection error on exactly the machine that runs it. The sweep only ever
    # wanted the text.
    root = pathlib.Path(atom.__file__).parent
    sources = (
        root / "model_engine" / "model_runner.py",
        root / "utils" / "forward_context.py",
    )
    probed: set[str] = set()
    for path in sources:
        assert path.is_file(), f"driver source moved: {path}"
        src = path.read_text()
        probed |= set(re.findall(r'getattr\(\s*connector,\s*"([a-z_]+)"', src))
        probed |= set(re.findall(r"\bconnector\.([a-z_]+)\(", src))
        probed |= set(re.findall(r"\bconnector\.([a-z_]+)\b", src))
    probed.discard("_impl")
    assert probed, "the scan found nothing -- it has stopped matching the source"

    # Same regex-rot guard as the scheduler sweep: anchor on reads we know the
    # worker driver makes today, so a pattern that stops matching fails loudly
    # here rather than shrinking `probed` in silence. `close` is the whole point
    # of this sweep -- the member whose absence this test was written to catch.
    must_be_seen = {"close", "register_kv_caches", "start_load_kv", "get_finished"}
    lost = sorted(must_be_seen - probed)
    assert not lost, (
        "the scan no longer sees these known worker reads -- coverage silently "
        f"dropped: {lost}. Update the patterns (or this anchor set) intentionally."
    )

    for shell in (LMCacheOffloadConnector, MultiConnector):
        missing = sorted(n for n in probed if not _shell_exposes(shell, n))
        assert not missing, (
            f"The worker reads these off `connector`, but {shell.__name__} does "
            f"not expose them, so each silently takes its default: {missing}"
        )


def test_the_shells_no_impl_fallbacks_match_what_the_caller_unpacks():
    """Existence is not enough -- a fallback of the wrong SHAPE is worse.

    The sweep above catches a member the shell never defines. It does not catch
    a member the shell defines with a fallback the caller cannot consume, which
    is how `take_state_reports` returned three empty sets to
    `indexed, failed = take()` and took the engine worker down mid-run: every
    surviving TP rank then blocked forever in the next collective, so the server
    accepted requests and returned nothing.

    Drive the shell with an `_impl` that defines nothing, and hold each
    remaining fallback against the contract its caller relies on. The set is
    exactly the tier/policy methods that are OPTIONAL on an impl: the state face
    (`take_state_reports`, `enqueue_state_*`), `chunk_size`, and the two prefill
    hints. The save/load lifecycle is no longer here -- it is declared abstract
    on `OffloadSchedulerMixin`, so those forwards are unconditional and every
    real impl defines them (proven by the two sibling sweeps); a no-`_impl`
    stub is not a valid impl for them.
    """
    from types import SimpleNamespace

    from atom.kv_transfer.offload.connector import LMCacheOffloadConnectorScheduler

    shell = object.__new__(LMCacheOffloadConnectorScheduler)
    shell._impl = SimpleNamespace()

    indexed, failed = shell.take_state_reports()  # `indexed, failed = take()`
    assert (indexed, failed) == (set(), set())

    assert shell.enqueue_state_stores([]) is False  # `bool(enqueue(stores))`
    assert shell.enqueue_state_loads([]) is False
    assert shell.should_park_partial_prefill_for_load(None) is False
    # Unchanged, so a connector with no opinion does not shrink the chunk.
    assert shell.adjust_prefill_chunk_after_alloc(None, 7) == 7


def test_every_unconditional_shell_forward_exists_on_every_impl():
    """The other half of the shell contract: a forward that does NOT guard.

    Two tests above cover the members the scheduler reads off the shell, and the
    getattr-guarded fallbacks the shell defines. Neither covers the third shape:
    a shell method whose body is a bare `return self._impl.NAME(...)`. When the
    variant `_impl` chosen for a layout does not define `NAME`, that forward
    raises AttributeError inside a scheduler step -- and because the step runs on
    every TP rank, one rank dies and the survivors block forever in the next
    collective. The shell has three `_impl` types (dense / kimi_k3 / dsv4), so an
    unconditional forward is only safe if the method resolves on all three.

    Scan the shell's own source for those bare forwards -- reading the source,
    not a hand-kept list, for the same reason the sweep above does -- and hold
    each forwarded name against every concrete impl through its full MRO.
    """
    import ast
    import inspect

    from atom.kv_transfer.offload.connector import LMCacheOffloadConnectorScheduler
    from atom.kv_transfer.offload.hybrid.dsv4.connector import DSV4OffloadScheduler

    shell_src = inspect.getsource(LMCacheOffloadConnectorScheduler)
    shell_ast = ast.parse(shell_src)
    (shell_cls,) = [n for n in shell_ast.body if isinstance(n, ast.ClassDef)]

    def _is_unconditional_forward(fn):
        """A method whose ONLY statement (past a docstring) forwards straight to
        `self._impl.<name>(...)` -- either `return self._impl.<name>(...)` or the
        bare void call `self._impl.<name>(...)`. No getattr, no `if callable`: if
        the impl lacks `<name>`, this raises AttributeError at call time."""
        body = [
            s
            for s in fn.body
            if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))
        ]
        if len(body) != 1:
            return None
        stmt = body[0]
        # `ast.Expr` is a void forward, which returns None implicitly.
        if not isinstance(stmt, (ast.Return, ast.Expr)):
            return None
        call = stmt.value
        if not isinstance(call, ast.Call):
            return None
        target = call.func  # self._impl.<name>
        if (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Attribute)
            and target.value.attr == "_impl"
            and isinstance(target.value.value, ast.Name)
            and target.value.value.id == "self"
        ):
            return target.attr
        return None

    forwards = sorted(
        {
            name
            for fn in shell_cls.body
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
            for name in [_is_unconditional_forward(fn)]
            if name
        }
    )
    assert forwards, "found no unconditional forwards -- the scan stopped matching"

    impls = {
        "dense": DenseOffloadScheduler,
        "kimi_k3": KimiK3OffloadScheduler,
        "qwen": QwenOffloadScheduler,
        "dsv4": DSV4OffloadScheduler,
    }
    broken = {
        layout: [name for name in forwards if not hasattr(cls, name)]
        for layout, cls in impls.items()
    }
    broken = {layout: names for layout, names in broken.items() if names}
    assert not broken, (
        "the shell forwards these unconditionally, but the named `_impl` does "
        "not define them, so the forward raises AttributeError mid-step and "
        f"wedges the TP group for that layout: {broken}"
    )


def test_offload_mixin_lifecycle_is_enforced_at_construction():
    """The abstract lifecycle contract is enforcement, not documentation.

    `OffloadSchedulerMixin` inherits `ABC`, so ABCMeta refuses to instantiate a
    subclass that leaves any of the seven save/load methods unimplemented. This is
    the mechanism that turns a missing forwarder into a construction-time
    TypeError instead of a silent no-op behind the delegating shell -- the
    failure mode that let DSV4 ship without `abandon_save`. (On a *plain* class
    `@abstractmethod` is collected but never enforced; this test would pass
    vacuously, so it also guards the `ABC` base itself.)
    """
    from atom.kv_transfer.offload._offload_common import OffloadSchedulerMixin

    class MissingAbandon(OffloadSchedulerMixin):
        def save_finished(self, req_id): ...

        def release_stalled_save(self, seq): ...

        def source_blocks_released(self, seq): ...

        def load_failed(self, req_id):
            return False

        def load_finished(self, req_id):
            return True

        def cancel_pending_load(self, seq): ...

        # abandon_save deliberately left unimplemented.

    with pytest.raises(TypeError, match="abandon_save"):
        MissingAbandon()

    class AllPresent(MissingAbandon):
        def abandon_save(self, req_id): ...

    AllPresent()  # the full contract constructs cleanly


def test_only_kimi_k3_wears_the_state_offload_face():
    """`has_state_tier` routes state stores and loads, so it must key on a
    property only the tier-hosting layout has. The shell defines every state
    forward, so forward presence cannot be that key -- the face type can. Only
    kimi_k3 hosts the state tier; dense and dsv4-page do not."""
    from atom.kv_transfer.offload._offload_common import StateOffloadFace
    from atom.kv_transfer.offload.hybrid.dsv4.connector import DSV4OffloadScheduler

    assert issubclass(KimiK3OffloadScheduler, StateOffloadFace)
    assert not issubclass(DenseOffloadScheduler, StateOffloadFace)
    assert not issubclass(DSV4OffloadScheduler, StateOffloadFace)


def test_state_offload_face_is_enforced_at_construction():
    """Like the lifecycle contract: an impl that claims the face but leaves a
    tier method unimplemented is a construction-time TypeError, not a shell
    forward that silently returns the no-tier default."""
    from atom.kv_transfer.offload._offload_common import StateOffloadFace

    class MissingReports(StateOffloadFace):
        def enqueue_state_loads(self, loads):
            return True

        def enqueue_state_stores(self, stores):
            return True

        def take_state_source_releases(self):
            return set()

        # take_state_reports deliberately left unimplemented.

    with pytest.raises(TypeError, match="take_state_reports"):
        MissingReports()


def test_shell_has_state_tier_tracks_the_face_not_forward_presence():
    """The regression `StateOffloadFace` closes: an `_impl` that merely *exposes*
    `enqueue_state_stores` (as any shell forward would) but is not a real state
    host must NOT read as tier-hosting. The old presence check said True here and
    routed state calls to a no-tier impl; the isinstance check says False."""
    from types import SimpleNamespace

    from atom.kv_transfer.offload.connector import (
        LMCacheOffloadConnectorScheduler as Shell,
    )

    shell = object.__new__(Shell)
    shell._impl = SimpleNamespace(enqueue_state_stores=lambda stores: False)
    assert shell.has_state_tier is False


# ── kimi_k3: the two joint legs report different identities ───────────────


def _k3_worker(*, tier: bool = True) -> KimiK3OffloadConnector:
    """Only what the joint overrides touch.

    `_state_tier` is a stand-in with no load running by default: these tests
    drive `_arm_joint_loads`/`_settle_joint` directly. A joint load is armed
    with or without a tier -- with no tier the state leg is failed for recompute
    (`_fail_state_loads`) and the park settles the pair into `failed_loading`
    once the KV leg lands, rather than letting the KV leg pass through as a
    phantom state-restore success. `tier=False` exercises that path.
    """
    c = KimiK3OffloadConnector.__new__(KimiK3OffloadConnector)
    c._joint_park = _JointPark()
    c._state_tier = SimpleNamespace(loads_unreported=set) if tier else None
    c._do_load = True
    return c


def _k3_load_req(req_id: str, generation: int = 0):
    """A load request shaped like `build_connector_meta`'s: it always attaches a
    `load_operation`, which is what makes the KV leg report the typed id."""
    return SimpleNamespace(
        req_id=req_id,
        load_spec=object(),
        load_operation=LoadOperationId(req_id, generation),
    )


class TestJointLegsShareOneCompletionIdentity:
    """The KV leg reports `LoadOperationId`, the state tier reports the bare id.

    Arming under the bare id parked nothing the KV leg could settle: the KV
    completion passed straight through and the engine could resume the suffix
    prefill while the state H2D was still writing the Active Slot. These pin
    the identity down with a real `LoadOperationId`, not two raw ids.
    """

    def test_a_park_armed_with_a_kv_id_answers_to_both_legs(self):
        park = _JointPark()
        kv_id = LoadOperationId("r1", 3)
        park.arm("r1", needs_kv=True, needs_state=True, kv_id=kv_id)
        assert park.waits_for(kv_id)
        assert park.waits_for("r1")

    def test_the_kv_leg_alone_does_not_wake_the_request(self):
        worker = _k3_worker()
        req = _k3_load_req("r1")
        meta = SimpleNamespace(state_loads=[("r1", 99, 0)], requests=[req])
        worker._arm_joint_loads(meta)

        # Exactly what the dense worker puts on the wire for this load.
        kv_report = {req.load_operation}
        done, failed = worker._settle_joint(kv_report, set(), set(), set())
        assert done == set(), "KV must not pass through while state is in flight"
        assert failed == set()

    def test_both_legs_wake_it_once_under_the_kv_identity(self):
        worker = _k3_worker()
        req = _k3_load_req("r1")
        worker._arm_joint_loads(
            SimpleNamespace(state_loads=[("r1", 99, 0)], requests=[req])
        )
        worker._settle_joint({req.load_operation}, set(), set(), set())
        done, failed = worker._settle_joint(set(), set(), {"r1"}, set())
        # The engine matches `finished_loading` against the operation it issued,
        # so the wake has to carry that identity, not the bare id.
        assert done == {req.load_operation}
        assert failed == set()
        assert not worker._joint_park.waits_for("r1")

    def test_either_leg_failing_fails_the_pair(self):
        worker = _k3_worker()
        req = _k3_load_req("r1")
        worker._arm_joint_loads(
            SimpleNamespace(state_loads=[("r1", 99, 0)], requests=[req])
        )
        worker._settle_joint({req.load_operation}, set(), set(), set())
        done, failed = worker._settle_joint(set(), set(), set(), {"r1"})
        assert done == set()
        assert failed == {req.load_operation}


class TestJointParkExpiry:
    """`_JointPark`'s abort/expiry/eviction exit (finding #3).

    A joint park is released only by both legs reporting. Three cases leave one
    leg forever unreported: the request is aborted mid-load (the KV leg is
    cancelled scheduler-side and never reports, while the state tier's leg still
    lands -- half a report cannot release the pair), a worker thread is killed
    mid-transfer, or a completion is dropped. Without an exit the key -- with its
    `_alias`/`_alias_of` -- sat in `_need` for the process's life, and worse,
    `_settle_joint` swallowed every later KV completion reusing the stale
    `kv_id`. The abort signal is scheduler-side and cannot reach this worker-side
    park, so `reclaim_stale_parks` (swept from `get_finished`, on LMCache's
    save-abandon window) is the exit; re-admission is handled by `arm`'s purge.
    """

    def test_reclaim_evicts_parks_past_the_window_and_spares_fresh_ones(
        self, monkeypatch
    ):
        clock = {"t": 1000.0}
        monkeypatch.setattr(
            "atom.kv_transfer.offload.hybrid.kimi_k3.state_tier.monotonic",
            lambda: clock["t"],
        )
        park = _JointPark()
        old = LoadOperationId("old", 0)
        park.arm("old", needs_kv=True, needs_state=True, kv_id=old)
        clock["t"] = 1100.0  # 100s later
        fresh = LoadOperationId("fresh", 0)
        park.arm("fresh", needs_kv=True, needs_state=True, kv_id=fresh)

        clock["t"] = 1100.0 + 30.0  # 130s: old is 130s stale, fresh 30s
        evicted = park.reclaim_stale_parks(60.0)

        assert evicted == 1
        assert not park.waits_for(old)
        assert park.waits_for(fresh)
        # Eviction, not settlement: no ready/failed manufactured for `old`.
        assert park.take_ready() == (set(), set())
        assert "old" not in park._alias and old not in park._alias_of

    def test_a_report_after_reclaim_fails_instead_of_wedging(self, monkeypatch):
        clock = {"t": 500.0}
        monkeypatch.setattr(
            "atom.kv_transfer.offload.hybrid.kimi_k3.state_tier.monotonic",
            lambda: clock["t"],
        )
        park = _JointPark()
        kv_id = LoadOperationId("r1", 0)
        park.arm("r1", needs_kv=True, needs_state=True, kv_id=kv_id)
        clock["t"] = 500.0 + 120.0
        assert park.reclaim_stale_parks(60.0) == 1

        # The lost report finally lands: not held, and it fails the pair.
        assert not park.waits_for("r1") and not park.waits_for(kv_id)
        assert park.fail_expired(kv_id) and park.take_ready() == (set(), {kv_id})

    def test_reclaim_lets_a_reused_kv_id_wake_a_new_load(self, monkeypatch):
        """The wedge finding #3 names: a stranded park swallowing later loads.

        Age a park past the window and reclaim it, then let a load report under
        the same `LoadOperationId`. Its completion must wake the request, not be
        absorbed by a surviving `waits_for` from the lost load: as a failure
        while it is the expired park's (no leg vouches for its state), normally
        once a new park is armed under it.
        """
        clock = {"t": 0.0}
        monkeypatch.setattr(
            "atom.kv_transfer.offload.hybrid.kimi_k3.state_tier.monotonic",
            lambda: clock["t"],
        )
        worker = _k3_worker()
        req = _k3_load_req("r1")
        worker._arm_joint_loads(
            SimpleNamespace(state_loads=[("r1", 99, 0)], requests=[req])
        )
        assert worker._joint_park.waits_for(req.load_operation)

        clock["t"] = 999.0  # long past any window
        assert worker._joint_park.reclaim_stale_parks(60.0) == 1
        assert not worker._joint_park.waits_for(req.load_operation)

        # The expired park's own KV report: woken, as a failure.
        done, failed = worker._settle_joint({req.load_operation}, set(), set(), set())
        assert done == set() and failed == {req.load_operation}

        # Reused by a new joint load, which arms afresh and settles normally.
        worker._arm_joint_loads(
            SimpleNamespace(state_loads=[("r1", 99, 0)], requests=[req])
        )
        done, failed = worker._settle_joint({req.load_operation}, set(), {"r1"}, set())
        assert done == {req.load_operation}, "reused kv_id must not be swallowed"
        assert failed == set()
        # The new park superseded the expired one's tombstone for good.
        done, failed = worker._settle_joint({req.load_operation}, set(), set(), set())
        assert done == {req.load_operation} and failed == set()

    def test_worker_reclaim_uses_the_save_abandon_window(self, monkeypatch):
        """`get_finished`'s sweep derives its window from LMCache's own
        save-abandon timeout, not a hardcoded constant."""
        clock = {"t": 0.0}
        monkeypatch.setattr(
            "atom.kv_transfer.offload.hybrid.kimi_k3.state_tier.monotonic",
            lambda: clock["t"],
        )
        monkeypatch.setattr(
            "atom.kv_transfer.offload.hybrid.kimi_k3.connector."
            "offload_save_abandon_timeout_s",
            lambda: 60.0,
        )
        worker = _k3_worker()
        req = _k3_load_req("r1")
        worker._arm_joint_loads(
            SimpleNamespace(state_loads=[("r1", 99, 0)], requests=[req])
        )

        clock["t"] = 30.0  # inside the window: spared
        worker._reclaim_stale_parks()
        assert worker._joint_park.waits_for(req.load_operation)

        clock["t"] = 90.0  # past the 60s window: evicted
        worker._reclaim_stale_parks()
        assert not worker._joint_park.waits_for(req.load_operation)

    def test_worker_reclaim_is_disabled_when_the_window_is_nonpositive(
        self, monkeypatch
    ):
        """`<= 0` means the operator turned the pin timeout off; matching the
        engine's pin/orphan-slot reconcilers, the sweep then does nothing."""
        clock = {"t": 0.0}
        monkeypatch.setattr(
            "atom.kv_transfer.offload.hybrid.kimi_k3.state_tier.monotonic",
            lambda: clock["t"],
        )
        monkeypatch.setattr(
            "atom.kv_transfer.offload.hybrid.kimi_k3.connector."
            "offload_save_abandon_timeout_s",
            lambda: 0.0,
        )
        worker = _k3_worker()
        req = _k3_load_req("r1")
        worker._arm_joint_loads(
            SimpleNamespace(state_loads=[("r1", 99, 0)], requests=[req])
        )
        clock["t"] = 10_000.0  # arbitrarily old
        worker._reclaim_stale_parks()
        assert worker._joint_park.waits_for(req.load_operation)


class _RecordingExecutor:
    def __init__(self, log: list, name: str) -> None:
        self._log = log
        self._name = name

    def shutdown(self, wait: bool = True) -> None:
        self._log.append((self._name, "shutdown", wait))


class _RecordingTier:
    def __init__(self, log: list) -> None:
        self._log = log

    def drain(self) -> None:
        self._log.append(("tier", "drain"))

    def shutdown(self) -> None:
        self._log.append(("tier", "shutdown"))


def test_worker_close_drains_tier_then_joins_all_executors():
    """Teardown order is load-bearing: the state tier drains (an in-flight copy
    finishes against a still-mapped KV pool) and joins its own threads before
    the base save/load pools go, and all of it before the pool is dropped."""
    log: list = []
    c = KimiK3OffloadConnector.__new__(KimiK3OffloadConnector)
    c._state_tier = _RecordingTier(log)
    c._save_executor = _RecordingExecutor(log, "save")
    c._load_executor = _RecordingExecutor(log, "load")

    c.close()

    assert log == [
        ("tier", "drain"),
        ("tier", "shutdown"),
        ("save", "shutdown", True),
        ("load", "shutdown", True),
    ]


def test_worker_close_is_a_noop_when_no_tier_was_built():
    """Under PP or a non-owning layout the tier is never built; close must still
    join the base executors and not crash on the missing tier."""
    log: list = []
    c = KimiK3OffloadConnector.__new__(KimiK3OffloadConnector)
    c._state_tier = None
    c._save_executor = _RecordingExecutor(log, "save")
    c._load_executor = _RecordingExecutor(log, "load")

    c.close()

    assert log == [("save", "shutdown", True), ("load", "shutdown", True)]
    # Idempotent: executors already shut down, no tier -> nothing more recorded.
    c.close()
    assert log == [
        ("save", "shutdown", True),
        ("load", "shutdown", True),
        ("save", "shutdown", True),
        ("load", "shutdown", True),
    ]


def test_the_park_does_not_leak_an_entry_per_joint_load():
    worker = _k3_worker()
    for i in range(4):
        req = _k3_load_req(f"r{i}")
        worker._arm_joint_loads(
            SimpleNamespace(state_loads=[(req.req_id, 99, 0)], requests=[req])
        )
        worker._settle_joint({req.load_operation}, set(), {req.req_id}, set())
    park = worker._joint_park
    assert park._need == {}
    assert park._alias == {}
    assert park._alias_of == {}


def test_with_no_tier_the_joint_load_fails_for_recompute():
    """No tier means the state leg cannot be served, so the pair must reach
    the engine as `failed_loading` (recompute), never as a phantom success.

    Arming a joint load with no tier and then failing its state leg
    (`_fail_state_loads`) leaves the park owing only the KV leg; when the KV
    completion lands, `_settle_joint` releases the pair into `failed_loading`
    -- and the park does not leak the entry, because that same KV completion
    is what releases it. Skipping the arm instead let the KV leg pass through
    as `finished_loading`, which `Scheduler._settle_state_load(ok=True)`
    miscounts as a state restore that never happened."""
    worker = _k3_worker(tier=False)
    req = _k3_load_req("r1")
    meta = SimpleNamespace(state_loads=[("r1", 99, 0)], requests=[req])
    worker._arm_joint_loads(meta)
    assert worker._joint_park.waits_for(req.load_operation)

    # `_start_state_loads` on the no-tier path fails the state leg.
    worker._start_state_loads(meta)
    # The KV leg has not landed yet: the pair is still held, not passed.
    done, failed = worker._settle_joint(set(), set(), set(), set())
    assert done == set()
    assert failed == set()
    assert worker._joint_park.waits_for(req.load_operation)

    # KV completion lands -> the pair resolves to failed, and nothing leaks.
    done, failed = worker._settle_joint({req.load_operation}, set(), set(), set())
    assert done == set(), "no phantom finished_loading with no tier"
    assert failed == {req.load_operation}
    assert not worker._joint_park.waits_for(req.load_operation)
    assert worker._joint_park._need == {}
    assert worker._joint_park._alias == {}
    assert worker._joint_park._alias_of == {}


def test_a_single_leg_request_still_passes_straight_through():
    """Nothing armed it, so neither channel may be held back."""
    worker = _k3_worker()
    kv_only = LoadOperationId("r9", 0)
    done, _failed = worker._settle_joint({kv_only}, set(), set(), set())
    assert done == {kv_only}
    done, _failed = worker._settle_joint(set(), set(), {"r8"}, set())
    assert done == {"r8"}


# ── kimi_k3: a re-stored prefix must survive the aggregator's tombstone ────


class TestStateStoreCompletionsCarryAGeneration:
    """`KVOutputAggregator` tombstones every `(channel, operation_id)` it has
    taken quorum on -- `should_tombstone` for the connector channel is
    `lambda _key: True`. Under a bare hash the second store of a re-evicted
    prefix was therefore dropped before quorum: its pin waited for stale
    reclamation and the CPU index never learned the bytes were back."""

    @staticmethod
    def _report(agg, op):
        out = KVConnectorOutput()
        out.connector_completions.add(
            ConnectorCompletion(STATE_INDEX_CHANNEL, op, True)
        )
        return agg.aggregate([out]).connector_completions

    def test_a_bare_hash_would_be_dropped_the_second_time(self):
        """Pins the aggregator behaviour this fix works around, so a change to
        it does not silently make the generation look unnecessary."""
        agg = KVOutputAggregator(world_size=1)
        assert self._report(agg, 4242) != set()
        assert self._report(agg, 4242) == set()

    def test_two_generations_of_one_hash_both_reach_the_engine(self):
        agg = KVOutputAggregator(world_size=1)
        first = StateStoreOperationId(4242, 1)
        second = StateStoreOperationId(4242, 2)
        assert self._report(agg, first) == {
            ConnectorCompletion(STATE_INDEX_CHANNEL, first, True)
        }
        assert self._report(agg, second) == {
            ConnectorCompletion(STATE_INDEX_CHANNEL, second, True)
        }

    def test_the_scheduler_half_keeps_the_operation_whole(self):
        """`connector_completion` used to narrow the id to `int`, which would
        undo the generation on the way to `settle_state_store`."""
        s = _k3_scheduler()
        op = StateStoreOperationId(4242, 7)
        assert s.connector_completion(
            ConnectorCompletion(STATE_INDEX_CHANNEL, op, True)
        )
        indexed, failed = s.take_state_reports()
        assert indexed == {op}
        assert failed == set()


class _Obj:
    """A MemoryObj's reference count, and nothing else."""

    def __init__(self, size: int = 1024) -> None:
        self.refs = 1
        self.size = size

    def ref_count_up(self) -> None:
        self.refs += 1

    def ref_count_down(self) -> None:
        assert self.refs > 0, "reference discharged twice"
        self.refs -= 1

    def get_ref_count(self) -> int:
        return self.refs

    def get_size(self) -> int:
        return self.size


class _LRUPolicy:
    """LMCache's `LRUCachePolicy.update_on_hit`."""

    def update_on_hit(self, key, cache) -> None:
        cache.move_to_end(key)


class _LocalCPU:
    """`storage_manager` over LocalCPU's rules.

    `batched_put` adopts an object with its own reference unless the key is
    already resident (LocalCPU refuses duplicates), then drops the caller's.
    `get` does not touch the LRU (`get_blocking` only takes a reference).
    `evict_oldest` is the pool making room for KV: oldest first, skipping
    anything another holder still references.
    """

    def __init__(self) -> None:
        self.hot: OrderedDict = OrderedDict()
        # A second backend (LocalDisk) for presence only: `contains` answers
        # from it, `get` does not read it (no test loads a disk-only image).
        self.disk: dict = {}
        self.puts = 0
        self.local_cpu_backend = SimpleNamespace(
            cpu_lock=threading.Lock(), hot_cache=self.hot, cache_policy=_LRUPolicy()
        )

    def batched_put(self, keys, objs) -> None:
        self.puts += 1
        for k, o in zip(keys, objs, strict=True):
            if k not in self.hot:
                o.ref_count_up()
                self.hot[k] = o
            o.ref_count_down()

    def get(self, key):
        o = self.hot.get(key)
        if o is not None:
            o.ref_count_up()
        return o

    def contains(self, key):
        if key in self.hot:
            return "LocalCPUBackend"
        return "LocalDiskBackend" if key in self.disk else None

    def spill_to_disk(self, key) -> None:
        """LocalCPU evicted `key`; the disk backend still holds a copy."""
        self.disk[key] = True
        self.hot.pop(key).ref_count_down()

    def remove(self, key) -> int:
        o = self.hot.pop(key, None)
        if o is None:
            return 0
        o.ref_count_down()
        return 1

    def evict_oldest(self):
        for k, o in self.hot.items():
            if o.get_ref_count() == 1:
                self.hot.pop(k).ref_count_down()
                return k
        return None


def _lru_codec(storage, max_entries):
    codec = StateByteCodec(
        backend=SimpleNamespace(
            page_unit_views=lambda units: [], state_entry_views=lambda slot: []
        ),
        staged=SimpleNamespace(
            pack_units=lambda backend, units, obj: None, unpack=lambda o, v: None
        ),
        entry_bytes=1024,
        model_name="qwen",
        world_size=1,
        worker_id=0,
        layout_id="L",
        max_cache_bytes=None if max_entries is None else max_entries * 1024,
    )
    codec.bind_storage_manager(storage)
    allocated = []

    def allocate(nbytes):
        allocated.append(_Obj(nbytes))
        return allocated[-1]

    codec._allocate = allocate
    return codec, allocated


def _kv(pool, name):
    pool.hot[name] = _Obj()


# ── the codec: touch, get and re-store refresh LMCache's LRU ───────────────


class TestCodecRefresh:
    def test_a_touch_moves_the_image_past_older_kv(self, lmcache_key):
        pool = _LocalCPU()
        codec, _ = _lru_codec(pool, max_entries=None)
        assert codec.put(1, [])
        _kv(pool, "kv-chunk")
        assert codec.touch(1) is TouchResult.REFRESHED
        assert pool.evict_oldest() == "kv-chunk"
        assert codec.key(1) in pool.hot

    def test_a_touch_reports_an_evicted_image_gone(self, lmcache_key):
        pool = _LocalCPU()
        codec, _ = _lru_codec(pool, max_entries=3)
        assert codec.put(1, []) and codec.put(2, []) and codec.put(3, [])
        assert pool.remove(codec.key(2))
        assert codec.touch(2) is TouchResult.GONE
        assert codec.put(4, [])
        assert codec.key(1) in pool.hot, "a gone image no longer counts against the cap"

    def test_a_resume_refreshes_the_image(self, lmcache_key):
        """`get_blocking` takes a reference and nothing else."""
        pool = _LocalCPU()
        codec, objs = _lru_codec(pool, max_entries=None)
        assert codec.put(1, [])
        _kv(pool, "kv-chunk")
        assert codec.get(1, 0)
        assert objs[0].refs == 1, "the load's reference is discharged"
        assert pool.evict_oldest() == "kv-chunk"

    def test_a_resident_image_is_refreshed_not_stored_twice(self, lmcache_key):
        pool = _LocalCPU()
        codec, objs = _lru_codec(pool, max_entries=2)
        released = []
        assert codec.put(1, [])
        _kv(pool, "kv-chunk")
        assert codec.put(1, [], on_source_released=lambda: released.append(True))

        assert len(objs) == 1, "no second image-sized allocation and D2H"
        assert released == [True], "the source units must still be handed back"
        assert pool.evict_oldest() == "kv-chunk"

    def test_an_evicted_image_is_stored_again(self, lmcache_key):
        pool = _LocalCPU()
        codec, objs = _lru_codec(pool, max_entries=2)
        assert codec.put(1, [])
        pool.evict_oldest()
        assert codec.put(1, [])
        assert len(objs) == 2 and codec.key(1) in pool.hot

    def test_the_cap_retires_the_least_recently_used_image(self, lmcache_key):
        """Not the oldest store: the image a touch kept warm survives."""
        pool = _LocalCPU()
        codec, objs = _lru_codec(pool, max_entries=2)
        assert codec.put(1, []) and codec.put(2, [])
        assert codec.touch(1) is TouchResult.REFRESHED
        assert codec.put(3, [])

        assert codec.key(2) not in pool.hot
        assert objs[1].refs == 0, "a retired image goes back to the allocator"
        assert codec.key(1) in pool.hot and codec.key(3) in pool.hot

    @pytest.mark.parametrize(
        "missing",
        [
            "local_cpu_backend",
            "local_cpu_backend.cpu_lock",
            "local_cpu_backend.hot_cache",
            "local_cpu_backend.cache_policy",
            "cache_policy.update_on_hit",
        ],
    )
    def test_without_the_lru_internals_a_touch_only_confirms_presence(
        self, lmcache_key, missing, caplog
    ):
        """An LMCache whose internals moved keeps serving loads; bind warns
        once, naming what is missing, and a touch adds no second warning."""
        pool = _LocalCPU()
        if missing == "local_cpu_backend":
            del pool.local_cpu_backend
        elif missing == "cache_policy.update_on_hit":
            pool.local_cpu_backend.cache_policy = SimpleNamespace()
        else:
            setattr(pool.local_cpu_backend, missing.split(".")[1], None)
        with caplog.at_level(logging.WARNING, logger="atom"):
            codec, _ = _lru_codec(pool, max_entries=None)
            assert codec.put(1, [])
            assert codec.touch(1) is TouchResult.PRESENT
        warned = [r.message for r in caplog.records]
        assert len(warned) == 1 and missing in warned[0]
        pool.hot.clear()
        assert codec.touch(1) is TouchResult.GONE

    def test_the_lru_is_resolved_once_at_bind(self, lmcache_key):
        pool = _LocalCPU()
        codec, _ = _lru_codec(pool, max_entries=None)
        assert codec.put(1, [])
        _kv(pool, "kv-chunk")
        pool.local_cpu_backend = None
        assert codec.touch(1) is TouchResult.REFRESHED
        assert pool.evict_oldest() == "kv-chunk"

    def test_a_presence_only_touch_is_warned_once(self, lmcache_key, caplog):
        """A disk-only image is still readable, but its LRU was not refreshed:
        that must not be silent, and must not be one warning per touch."""
        pool = _LocalCPU()
        codec, _ = _lru_codec(pool, max_entries=None)
        assert codec.put(1, []) and codec.put(2, [])
        pool.spill_to_disk(codec.key(2))
        with caplog.at_level(logging.WARNING, logger="atom"):
            assert codec.touch(1) is TouchResult.REFRESHED
            assert codec.touch(2) is TouchResult.PRESENT
            assert codec.touch(2) is TouchResult.PRESENT
            assert codec.touch(3) is TouchResult.GONE
        warned = [r for r in caplog.records if "touches_unrefreshed" in r.message]
        assert len(warned) == 1

    def test_a_disk_only_image_is_stored_back_into_the_cpu_tier(self, lmcache_key):
        """The put fast path is for an image LocalCPU still holds, not for
        one only the disk does."""
        pool = _LocalCPU()
        codec, objs = _lru_codec(pool, max_entries=None)
        assert codec.put(1, [])
        pool.spill_to_disk(codec.key(1))
        released = []
        assert codec.put(1, [], on_source_released=lambda: released.append(True))
        assert pool.puts == 2 and len(objs) == 2
        assert codec.key(1) in pool.hot
        assert released == [True]


# ── the connector: touches out in the metadata, verdicts back by quorum ────


def _touch_worker(tier):
    c = KimiK3OffloadConnector.__new__(KimiK3OffloadConnector)
    c._state_tier = tier
    c._touch_verdicts = {}
    c._warned_touch_failure = False
    return c


def _reported(worker):
    out = KVConnectorOutput()
    worker._emit_touch_verdicts(out)
    return out.connector_completions


def _reports(touch_id, *, resident, refreshed):
    return {
        ConnectorCompletion(STATE_TOUCH_CHANNEL, touch_id, resident),
        ConnectorCompletion(STATE_TOUCH_REFRESH_CHANNEL, touch_id, refreshed),
    }


class TestConnectorTouches:
    def test_the_worker_touches_and_reports_each_verdict(self):
        touched = []

        found = {1: TouchResult.REFRESHED, 2: TouchResult.GONE, 3: TouchResult.PRESENT}

        def touch(h):
            touched.append(h)
            return found[h]

        worker = _touch_worker(SimpleNamespace(codec=SimpleNamespace(touch=touch)))
        ids = [StateTouchId(1, 0), StateTouchId(2, 1), StateTouchId(3, 2)]
        worker._touch_states(SimpleNamespace(state_touches=ids))
        assert touched == [1, 2, 3]
        # Only a present-but-unrefreshed image reports unrefreshed.
        assert _reported(worker) == (
            _reports(ids[0], resident=True, refreshed=True)
            | _reports(ids[1], resident=False, refreshed=True)
            | _reports(ids[2], resident=True, refreshed=False)
        )
        assert _reported(worker) == set(), "drained once"

    def test_start_load_kv_touches(self, monkeypatch):
        monkeypatch.setattr(DenseOffloadConnector, "start_load_kv", lambda s, m: None)
        worker = _touch_worker(
            SimpleNamespace(
                codec=SimpleNamespace(touch=lambda h: TouchResult.REFRESHED)
            )
        )
        meta = LMCacheOffloadMetadata()
        meta.state_touches = [StateTouchId(7, 0)]
        worker.start_load_kv(meta)
        assert _reported(worker) == _reports(
            StateTouchId(7, 0), resident=True, refreshed=True
        )

    def test_with_no_tier_every_image_is_gone(self):
        worker = _touch_worker(None)
        worker._touch_states(SimpleNamespace(state_touches=[StateTouchId(1, 0)]))
        assert _reported(worker) == _reports(
            StateTouchId(1, 0), resident=False, refreshed=True
        )

    def test_a_failing_touch_is_unrefreshed_and_logged_once(self, caplog):
        """A raising touch keeps the image (resident) but is not a refresh;
        a drifted LMCache raises on every touch, so one traceback."""

        def touch(h):
            raise RuntimeError("backend hiccup")

        worker = _touch_worker(SimpleNamespace(codec=SimpleNamespace(touch=touch)))
        ids = [StateTouchId(1, 0), StateTouchId(2, 1), StateTouchId(1, 2)]
        with caplog.at_level(logging.WARNING, logger="atom"):
            worker._touch_states(SimpleNamespace(state_touches=ids[:2]))
            worker._touch_states(SimpleNamespace(state_touches=ids[2:]))
        assert _reported(worker) == set().union(
            *(_reports(i, resident=True, refreshed=False) for i in ids)
        )
        assert [r.exc_info is not None for r in caplog.records] == [True]

    def _scheduler(self, monkeypatch):
        monkeypatch.setattr(
            DenseOffloadScheduler,
            "build_connector_meta",
            lambda self: LMCacheOffloadMetadata(),
        )
        s = _k3_scheduler()
        s._refresh_save_stall = lambda: None
        return s

    def test_each_touch_is_a_distinct_identity_drained_once(self, monkeypatch):
        s = self._scheduler(monkeypatch)
        assert s.enqueue_state_touches([5, 5])
        meta = s.build_connector_meta()
        assert meta.state_touches == [StateTouchId(5, 0), StateTouchId(5, 1)]
        assert s.build_connector_meta().state_touches == []

    def test_one_rank_missing_the_image_makes_it_gone(self, monkeypatch):
        s = self._scheduler(monkeypatch)
        for op, ok in ((StateTouchId(5, 0), True), (StateTouchId(5, 1), False)):
            handled = s.connector_completion(
                ConnectorCompletion(STATE_TOUCH_CHANNEL, op, ok)
            )
            assert handled is None, "handled, but not a terminal save"
        s.connector_completion(
            ConnectorCompletion(STATE_TOUCH_CHANNEL, StateTouchId(6, 2), True)
        )
        assert s.take_state_touch_verdicts() == {5: False, 6: True}
        assert s.take_state_touch_verdicts() == {}

    def test_both_touch_reports_reach_quorum_across_tp(self, monkeypatch):
        """Each rank files a residency and a refresh report per touch; one
        rank that only found the image present counts the touch unrefreshed
        without making it gone."""
        touch = StateTouchId(5, 0)
        outputs = []
        for result in (TouchResult.REFRESHED, TouchResult.PRESENT):
            worker = _touch_worker(
                SimpleNamespace(codec=SimpleNamespace(touch=lambda h, r=result: r))
            )
            worker._touch_states(SimpleNamespace(state_touches=[touch]))
            outputs.append(KVConnectorOutput(connector_completions=_reported(worker)))
        merged = KVOutputAggregator(world_size=2).aggregate(outputs)
        s = self._scheduler(monkeypatch)
        monkeypatch.setattr(
            OffloadSchedulerMixin, "get_statistics", lambda self: {"load_requests": 3}
        )
        for completion in merged.connector_completions:
            assert s.connector_completion(completion) is None, "not a save"
        assert s.take_state_touch_verdicts() == {5: True}
        assert s.get_statistics() == {
            "load_requests": 3,
            "state_touches_unrefreshed": 1,
        }


# ── kimi_k3: loads must not queue behind a backlog of stores ───────────────

_COPY_DONE = SimpleNamespace(synchronize=lambda: None)


class TestStateLoadsAndStoresRunInSeparateLanes:
    """A load is on the TTFT critical path and a store is not, but one serial
    executor made that ordering unenforceable: a load submitted in a later step
    sat behind every store already queued, and a stuck store blocked all of
    them. Putting same-step loads first cannot overtake queued work."""

    class _BlockingCodec:
        """A codec whose stores hang until released; loads always land."""

        def close(self):
            pass

        def __init__(self):
            self.gate = threading.Event()
            self.loaded = threading.Event()

        def put(self, h, unit_ids, on_source_released=None, deadline=None):
            self.gate.wait(timeout=5)
            if on_source_released is not None:
                on_source_released()
            return True

        def get(self, h, slot, deadline=None):
            self.loaded.set()
            return True

    def _tier(self, codec, **kw):
        from atom.kv_transfer.offload.hybrid.kimi_k3.state_tier import (
            StateOffloadTier,
        )

        return StateOffloadTier(codec, **kw)

    def test_a_load_lands_while_a_store_is_still_stuck(self):
        codec = self._BlockingCodec()
        tier = self._tier(codec)
        try:
            for gen in range(4):
                tier.submit_store(StateStoreOperationId(gen, gen + 1), (0,), _COPY_DONE)
            tier.submit_load("r1", 77, 0)
            assert codec.loaded.wait(
                timeout=5
            ), "the load waited behind the store backlog"
            done, failed = tier.get_finished()
            assert done == {"r1"}
            assert failed == set()
        finally:
            codec.gate.set()
            tier.shutdown()

    def test_one_lane_serialises_the_load_behind_the_inflight_store(self):
        """`staging_lanes=1` serialises the two lanes: a load waits out the
        single in-flight store, but still not the backlog behind it. It does
        *not* change standing HBM -- the staging buffer is per-thread and both
        executors are `max_workers=1`, so HBM is two buffers either way; this
        knob only gates load/store concurrency, which is what this asserts."""
        codec = self._BlockingCodec()
        tier = self._tier(codec, staging_lanes=1)
        try:
            for gen in range(3):
                tier.submit_store(StateStoreOperationId(gen, gen + 1), (0,), _COPY_DONE)
            tier.submit_load("r1", 77, 0)
            assert not codec.loaded.wait(timeout=0.2), "held by the in-flight store"
            codec.gate.set()
            assert codec.loaded.wait(timeout=5)
        finally:
            codec.gate.set()
            tier.shutdown()

    def test_the_oldest_store_age_is_visible_while_it_hangs(self):
        codec = self._BlockingCodec()
        tier = self._tier(codec)
        try:
            assert tier.oldest_store_age_s() == 0.0
            tier.submit_store(StateStoreOperationId(1, 1), (0,), _COPY_DONE)
            assert tier.oldest_store_age_s() >= 0.0
            assert len(tier._store_submitted_at) == 1
        finally:
            codec.gate.set()
            tier.drain()
            assert tier.oldest_store_age_s() == 0.0
            tier.shutdown()

    class _EarlyReleaseCodec:
        """`put` releases the source (D2H drained) and then stalls in the CPU
        `batched_put`, so a drain can observe the early release *before* the
        store completes -- exactly the window the source/store split exists
        for."""

        def close(self):
            pass

        def __init__(self):
            self.released = threading.Event()
            self.gate = threading.Event()

        def put(self, h, unit_ids, on_source_released=None, deadline=None):
            if on_source_released is not None:
                on_source_released()  # D2H is done here, CPU put is not
            self.released.set()
            self.gate.wait(timeout=5)
            return True

        def get(self, h, slot, deadline=None):
            return True

    def test_source_release_is_emitted_once_early_not_again_at_store_end(self):
        """The release must land the instant the D2H drains (before the CPU
        put), and must not be re-emitted when `_do_store` returns. A second
        emission across two engine drains double-unpins the same record."""
        codec = self._EarlyReleaseCodec()
        tier = self._tier(codec)
        op = StateStoreOperationId(1, 1)
        try:
            tier.submit_store(op, (0,), _COPY_DONE)
            assert codec.released.wait(timeout=5), "the D2H callback never fired"
            # Early: units handed back while the CPU put is still running.
            assert tier.take_source_releases() == {op}
            # Finish the store; the end-of-store backstop must stay silent.
            codec.gate.set()
            tier.drain()
            assert tier.take_source_releases() == set(), "source release re-emitted"
            assert tier.take_store_reports() == ({op}, set())
        finally:
            codec.gate.set()
            tier.shutdown()

    def test_a_refused_store_still_releases_its_units(self):
        """A refused allocation never fires the D2H callback and never read the
        units, so the backstop must release them -- withholding it would hold an
        image out of the KV pool until the stale reclaimer noticed."""

        class _RefuseCodec:
            def close(self):
                pass

            def put(self, h, unit_ids, on_source_released=None, deadline=None):
                return False  # allocation refused; callback never reached

            def get(self, h, slot, deadline=None):
                return True

        tier = self._tier(_RefuseCodec())
        op = StateStoreOperationId(2, 1)
        try:
            tier.submit_store(op, (0,), _COPY_DONE)
            tier.drain()
            assert tier.take_source_releases() == {op}
            assert tier.take_store_reports() == (set(), {op})
        finally:
            tier.shutdown()

    def test_a_throwing_store_still_releases_its_units(self):
        """A throwing `pack` drains the device before it propagates, so the GPU
        has stopped reading the units by the time control returns -- the backstop
        releases them and the store is reported failed, not lost."""

        class _ThrowCodec:
            def close(self):
                pass

            def put(self, h, unit_ids, on_source_released=None, deadline=None):
                raise RuntimeError("pack blew up")

            def get(self, h, slot, deadline=None):
                return True

        tier = self._tier(_ThrowCodec())
        op = StateStoreOperationId(3, 1)
        try:
            tier.submit_store(op, (0,), _COPY_DONE)
            tier.drain()
            assert tier.take_source_releases() == {op}
            assert tier.take_store_reports() == (set(), {op})
        finally:
            tier.shutdown()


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


@pytest.mark.parametrize("cache_seed, salt", [(11, "11"), (12, "12"), (-1, "")])
def test_a_dsv4_prompt_carries_its_media_salt_to_lookup_save_and_load(cache_seed, salt):
    asked = []

    class _SaltLookupClient(_LookupClient):
        def lookup(self, token_ids, lookup_id, **kwargs):
            asked.append(kwargs)
            return self.hit

    sched = _scheduler()
    sched._lookup_client = _SaltLookupClient(hit=12)
    loader, saver = _consumer_seq(950), _consumer_seq(951)
    loader.cache_seed = saver.cache_seed = cache_seed
    saver.num_cached_tokens = 16
    sched._save_tracker["951"] = [saver, 0]

    sched.get_num_new_matched_tokens(loader)
    sched.update_state_after_alloc(loader)
    load, save = sched.build_connector_meta().requests

    expected = {"request_configs": {"lmcache.tag.cache_salt": salt}} if salt else {}
    assert asked and all(kwargs == expected for kwargs in asked)
    assert (load.load_spec is not None, load.cache_salt) == (True, salt)
    assert (save.save_spec is not None, save.cache_salt) == (True, salt)


@pytest.mark.parametrize("cache_seed", [11, -1])
def test_a_dsv4_slot_boundary_hash_chains_from_the_cache_seed(cache_seed):
    """The SLOT boundary hash is the one `BlockManager` chains from the same
    `cache_seed`."""
    sched = _stateful_scheduler(hit=0)
    seq = _stateful_seq(
        req_id=730, num_prompt_tokens=16_384, num_cached_tokens=8192, group=2
    )
    seq.cache_seed = cache_seed
    sched._save_tracker["730"] = [seq, 0]

    request = sched.build_connector_meta().requests[0]

    parent = cache_seed
    for start in range(0, 8192, 256):
        parent = BlockManager.compute_hash(seq.token_ids[start : start + 256], parent)
    assert request.slot_save_spec.boundary_block_hash == parent


class TestAStateStoreWaitsForTheCopyThatFillsItsUnits:
    """A checkpoint is READY once the batch carrying its slot->PAGE copy is
    issued, not once the copy has run, and its store rides a later step's
    metadata. The gather runs on the packer's own stream, so without a fence it
    could read the PAGE units before the copy lands and file their previous
    occupant's bytes under a valid prefix hash. The connector records one event
    on the current stream per step and the tier waits on it before `put`."""

    class _Event:
        def __init__(self, log, fail=False):
            self.log, self.fail, self.stream = log, fail, None

        def record(self, stream):
            self.stream = stream
            self.log.append("record")

        def synchronize(self):
            self.log.append("synchronize")
            if self.fail:
                raise RuntimeError("HIP error: an illegal memory access")

    class _Codec:
        def close(self):
            pass

        def __init__(self, log):
            self.log = log

        def put(self, h, unit_ids, on_source_released, deadline=None):
            self.log.append("put")
            on_source_released()
            return True

    def test_the_tier_waits_on_the_fence_before_it_gathers(self):
        log = []
        tier = StateOffloadTier(self._Codec(log))
        op = StateStoreOperationId(1, 1)
        try:
            tier.submit_store(op, (0,), self._Event(log))
            tier.drain()
            assert log == ["synchronize", "put"]
            assert tier.take_store_reports() == ({op}, set())
        finally:
            tier.shutdown()

    def test_a_fence_that_raises_fails_the_store_and_releases_its_units(self):
        log = []
        tier = StateOffloadTier(self._Codec(log))
        op = StateStoreOperationId(2, 1)
        try:
            tier.submit_store(op, (0,), self._Event(log, fail=True))
            tier.drain()
            assert "put" not in log
            assert tier.take_source_releases() == {op}
            assert tier.take_store_reports() == (set(), {op})
        finally:
            tier.shutdown()

    def _worker(self, log):
        submitted = []

        class _Tier:
            def submit_store(self, *args, deadline):
                assert deadline is None  # LMCache sets no read deadline
                log.append("submit")
                submitted.append(args)

        worker = _k3_worker()
        worker._state_tier = _Tier()
        worker._store_failed_no_tier = set()
        return worker, submitted

    def test_one_fence_on_the_current_stream_rides_every_store(self, monkeypatch):
        log, events, stream = [], [], object()

        def _event():
            events.append(self._Event(log))
            return events[-1]

        monkeypatch.setattr(torch.cuda, "Event", _event)
        monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
        worker, submitted = self._worker(log)
        a, b = StateStoreOperationId(1, 1), StateStoreOperationId(2, 1)
        worker._start_state_stores(
            SimpleNamespace(state_stores=[(a, [3, 4]), (b, [5])])
        )
        assert len(events) == 1 and events[0].stream is stream
        assert log == ["record", "submit", "submit"]
        assert submitted == [(a, (3, 4), events[0]), (b, (5,), events[0])]
        assert worker._store_failed_no_tier == set()

    def test_no_fence_fails_the_step_stores_instead_of_gathering(self, monkeypatch):
        class _BrokenEvent:
            @staticmethod
            def record(_stream):
                raise RuntimeError("sticky HIP error")

        monkeypatch.setattr(torch.cuda, "Event", _BrokenEvent)
        monkeypatch.setattr(torch.cuda, "current_stream", object)
        worker, submitted = self._worker([])
        a, b = StateStoreOperationId(1, 1), StateStoreOperationId(2, 1)
        worker._start_state_stores(SimpleNamespace(state_stores=[(a, [3]), (b, [5])]))
        assert submitted == []
        assert worker._store_failed_no_tier == {a, b}


class TestBothSavePathsKeepTheAsyncSaveContract:
    """The dense KV save and the Kimi-K3 state store keep the contract written
    out in `_offload_common.py`: one fence per step on the current stream,
    carried into the save thread and waited on before the source is read, and
    per save at most one source release and exactly one terminal. The state
    store's release and failure paths are covered in the two classes above."""

    _Event = TestAStateStoreWaitsForTheCopyThatFillsItsUnits._Event

    @staticmethod
    def _worker(log):
        worker = KimiK3OffloadConnector(
            SimpleNamespace(
                kv_transfer_config={"kv_role": "offload"},
                kv_cache_block_size=4,
                decode_context_parallel_size=1,
                tensor_parallel_size=1,
                kv_progress_doorbell_addr=None,
            )
        )
        worker.chunk_size = 8
        stored = []

        class _Engine:
            gpu_connector = object()

            @staticmethod
            def store(_tokens, **kwargs):
                log.append("store")
                stored.append(kwargs["producer_event"])

        worker._engine = _Engine()
        terminals = []
        record = worker._record_store_terminal

        def _record_store_terminal(req, succeeded):
            terminals.append(succeeded)
            record(req, succeeded)

        worker._record_store_terminal = _record_store_terminal
        return worker, stored, terminals

    @staticmethod
    def _save(req_id=51):
        return LMCacheReqMeta(
            req_id=req_id,
            token_ids=list(range(8)),
            block_ids=[3],
            save_spec=SaveSpec(skip_leading_tokens=0),
            save_operation=SaveOperationId(req_id=req_id, generation=1),
        )

    @staticmethod
    def _join(worker):
        worker._save_executor.shutdown(wait=True)
        worker._load_executor.shutdown(wait=True)

    def test_each_path_fences_before_it_submits_and_waits_before_it_reads(
        self, monkeypatch
    ):
        log, events, stream = [], [], object()

        def _event():
            events.append(self._Event(log))
            return events[-1]

        monkeypatch.setattr(torch.cuda, "Event", _event)
        monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
        worker, stored, terminals = self._worker(log)
        submitted = []

        class _Tier:
            def submit_store(self, *args, deadline):
                log.append("submit_store")
                submitted.append(args)

        worker._state_tier = _Tier()
        op = StateStoreOperationId(7, 1)
        metadata = LMCacheOffloadMetadata()
        metadata.requests.append(self._save())
        metadata.state_stores.append((op, [4, 5]))
        try:
            worker.start_load_kv(metadata)
        finally:
            self._join(worker)
        state_fence, kv_fence = events
        assert state_fence.stream is stream and kv_fence.stream is stream
        assert submitted == [(op, (4, 5), state_fence)]
        assert stored == [kv_fence]
        assert log == ["record", "submit_store", "record", "synchronize", "store"]
        assert terminals == [True]

    def test_a_kv_fence_that_raises_fails_the_save_once_before_it_reads(self):
        log = []
        worker, stored, terminals = self._worker(log)
        req = self._save()
        try:
            worker._guard(
                "save",
                worker._do_save_req,
                req,
                producer_event=self._Event(log, fail=True),
            )
            assert worker.get_finished().finished_saving == {req.save_operation}
            assert worker.get_finished().finished_saving == set()
        finally:
            self._join(worker)
        assert log == ["synchronize"] and stored == []
        assert terminals == [False]

    def test_a_kv_store_that_raises_reports_one_failed_terminal(self):
        log = []
        worker, _stored, terminals = self._worker(log)

        def _store(_tokens, **_kwargs):
            log.append("store")
            raise RuntimeError("LocalCPU allocation failed")

        worker._engine.store = _store
        try:
            worker._guard(
                "save",
                worker._do_save_req,
                self._save(),
                producer_event=self._Event(log),
            )
        finally:
            self._join(worker)
        assert log == ["synchronize", "store"]
        assert terminals == [False]

    def test_a_state_store_handed_no_fence_fails_before_it_reads(self):
        with pytest.raises(ValueError):
            wait_save_fence(None)
        log = []
        codec = TestAStateStoreWaitsForTheCopyThatFillsItsUnits._Codec(log)
        tier = StateOffloadTier(codec)
        op = StateStoreOperationId(8, 1)
        try:
            tier.submit_store(op, (0,), None)
            tier.drain()
        finally:
            tier.shutdown()
        assert log == []
        assert tier.take_source_releases() == {op}
        assert tier.take_store_reports() == (set(), {op})

    @staticmethod
    def _lifecycle(log):
        return SaveLifecycle(
            threading.Lock(),
            release_source=lambda: log.append("release"),
            report_terminal=lambda ok: log.append(("terminal", ok)),
        )

    def test_a_lifecycle_releases_once_and_reports_one_terminal(self):
        log = []
        lifecycle = self._lifecycle(log)
        lifecycle.release_source()
        lifecycle.release_source()
        lifecycle.finish(True)
        lifecycle.finish(False)
        assert log == ["release", ("terminal", True)]

    def test_a_terminal_with_no_earlier_release_releases_first(self):
        log = []
        lifecycle = self._lifecycle(log)
        lifecycle.finish(False)
        lifecycle.release_source()
        assert log == ["release", ("terminal", False)]


@pytest.mark.parametrize("pp", [1, 4])
def test_m31_tier_horizon_is_the_budget_over_kv_bytes_per_token(monkeypatch, pp):
    """`lmcache_tier_horizon_tokens`, the size of cached_first's tier index:
    each rank's budget over its KV bytes per token, summed over the stages."""
    import atom.models.utils as model_utils
    from atom import config as config_mod
    from atom.kv_transfer.offload import config as offcfg

    monkeypatch.setenv("ATOM_M3_SPARSE_KV_NVFP4", "1")
    monkeypatch.setattr(config_mod, "_is_minimax_m3_config", lambda hf: True)
    split = (60,) if pp == 1 else (17, 17, 17, 9)
    starts = [sum(split[:i]) for i in range(pp)]
    monkeypatch.setattr(
        model_utils, "get_pp_indices", lambda n, r, s: (starts[r], starts[r] + split[r])
    )
    monkeypatch.setattr(
        offcfg,
        "build_lmcache_config",
        lambda _kvc=None: SimpleNamespace(max_local_cpu_size=400.0),
    )
    config = _m31_pp4_config(0)
    config.pipeline_parallel_size = pp
    per_token = 648 * 60 + 5280
    assert offcfg.lmcache_tier_horizon_tokens(config) == int(
        400 * 2**30 * pp / per_token
    )
    monkeypatch.setattr(
        offcfg,
        "build_lmcache_config",
        lambda _kvc=None: SimpleNamespace(max_local_cpu_size=0.0),
    )
    assert offcfg.lmcache_tier_horizon_tokens(config) is None
