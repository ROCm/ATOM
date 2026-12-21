# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU contracts for the native FABRIC allocation and PAGE layout adapter."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from atom.kv_transfer.disaggregation.types import KVTransferRegion
from atom.kv_transfer.pool.umbp import pool as umbp_pool
from atom.kv_transfer.pool.umbp.pool import UmbpPoolMemory, pool_id_for, share_group_for
from atom.kv_transfer.pool.umbp.settings import UmbpPoolSettings

ADDRESS = "unix:///unused-umbp-l1.sock"


def test_fabric_rejects_a_different_service_gpu_order():
    with pytest.raises(ValueError, match="device_offset=0"):
        UmbpPoolMemory(
            Mock(), "owner", "group", 1.0, device_offset=1, transport="fabric"
        )


def transfer(**extra):
    return {
        "kv_connector": "umbp_pool",
        "kv_connector_extra_config": {"address": ADDRESS, **extra},
    }


def page_region(arena, offset, unit_bytes, num_blocks=8, reverse_indexed=False):
    return KVTransferRegion(
        base_addr=arena.data_ptr() + offset,
        total_bytes=num_blocks * unit_bytes,
        unit_bytes=unit_bytes,
        reverse_indexed=reverse_indexed,
    )


@pytest.fixture
def fabric_owner(monkeypatch):
    owners = []

    def make(ratio=1.0):
        client = Mock()
        native = Mock(spec=["allocate", "bind_layout", "close"])
        constructor = Mock(return_value=native)
        monkeypatch.setattr(
            umbp_pool, "_load_native_l1_helpers", lambda: (constructor, Mock())
        )
        memory = UmbpPoolMemory(
            client, "tray-a:atom:dp2:tp1", "compatible-kv", ratio, transport="fabric"
        )
        constructor.assert_called_once_with(
            client, "tray-a:atom:dp2:tp1", "compatible-kv"
        )
        owners.append(memory)
        return memory, native, client

    yield make
    for memory in owners:
        memory.close()


def test_allocate_returns_native_arena_without_another_allocation(
    fabric_owner, monkeypatch
):
    memory, native, client = fabric_owner()
    arena = torch.empty(1024, dtype=torch.uint8, device="cpu")
    native.allocate.return_value = arena
    fallback = Mock(side_effect=AssertionError("unexpected adapter allocation"))
    monkeypatch.setattr(torch, "zeros", fallback)

    assert memory.allocate(1024, arena.device) is arena
    native.allocate.assert_called_once_with(1024, arena.device)
    fallback.assert_not_called()
    client.attach.assert_not_called()

    with pytest.raises(NotImplementedError, match="second paged pool"):
        memory.allocate(1024, arena.device)
    assert native.allocate.call_count == 1


@pytest.mark.parametrize(
    "ratio,num_blocks,slots,layout",
    [
        (1.0, 8, 8, [(256, 8), (32, 16)]),
        (0.5, 8, 4, [(288, 8), (96, 16)]),
        (0.5, 7, 4, [(280, 8), (80, 16)]),
    ],
)
def test_bind_layout_registers_the_shared_tail_of_each_region(
    fabric_owner, ratio, num_blocks, slots, layout
):
    memory, native, client = fabric_owner(ratio)
    arena = torch.empty(1024, dtype=torch.uint8, device="cpu")
    native.allocate.return_value = arena
    allocated = memory.allocate(1024, arena.device)
    # Different block sizes and non-address order expose per-region offset
    # mistakes. The private prefix of each region must remain unregistered.
    regions = [
        page_region(allocated, 256, 8, num_blocks),
        page_region(allocated, 32, 16, num_blocks),
    ]

    memory.bind_layout(allocated, regions, num_blocks)

    native.bind_layout.assert_called_once_with(arena, slots, layout)
    assert native.bind_layout.call_args.args[0] is arena
    client.attach.assert_not_called()
    client.bind_layout.assert_not_called()


@pytest.mark.parametrize(
    "region_specs,match",
    [
        ([(0, 16, False), (96, 8, False)], "overlap"),
        ([(-8, 8, False)], "leave the pool"),
        ([(1000, 8, False)], "leave the pool"),
        ([(0, 8, True)], "reverse-indexed"),
    ],
    ids=["overlap", "before-arena", "past-arena", "reverse-indexed"],
)
def test_invalid_page_layout_is_rejected_before_native_registration(
    fabric_owner, region_specs, match
):
    memory, native, client = fabric_owner()
    arena = torch.empty(1024, dtype=torch.uint8, device="cpu")
    native.allocate.return_value = arena
    memory.allocate(1024, arena.device)
    regions = [
        page_region(arena, offset, unit, reverse_indexed=reverse)
        for offset, unit, reverse in region_specs
    ]

    with pytest.raises(NotImplementedError, match=match):
        memory.bind_layout(arena, regions, 8)

    native.bind_layout.assert_not_called()
    client.attach.assert_not_called()


@pytest.mark.parametrize("operation", ["allocate", "bind_layout"])
def test_native_errors_propagate_without_ipc_fallback(fabric_owner, operation):
    memory, native, client = fabric_owner()
    arena = torch.empty(1024, dtype=torch.uint8, device="cpu")
    native.allocate.return_value = arena
    getattr(native, operation).side_effect = RuntimeError("native FABRIC failed")

    with pytest.raises(RuntimeError, match="native FABRIC failed"):
        allocated = memory.allocate(1024, arena.device)
        if operation == "bind_layout":
            memory.bind_layout(allocated, [page_region(allocated, 0, 8)], 8)

    client.attach.assert_not_called()
    client.bind_layout.assert_not_called()


def test_default_settings_keep_the_ipc_pool_name():
    settings = UmbpPoolSettings.from_transfer_config(transfer())
    config = SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_rank=2))

    assert settings.transport == "ipc"
    assert settings.node_id == ""
    assert settings.group == ""
    assert settings.share_ratio == 1.0
    assert pool_id_for(config, settings, rank=1) == "atom:dp2:tp1"


def test_extension_mori_refuses_is_rejected_for_fabric_without_changing_ipc(
    monkeypatch,
):
    module = SimpleNamespace(L1Client=Mock())
    refuse = Mock(side_effect=RuntimeError("needs a mori_umbp_l1 extension"))
    helpers = Mock(return_value=(Mock(), refuse))
    monkeypatch.setattr(umbp_pool, "_load_client_module", lambda: module)
    monkeypatch.setattr(umbp_pool, "_load_native_l1_helpers", helpers)
    with pytest.raises(RuntimeError, match="mori_umbp_l1 extension"):
        umbp_pool._connect(UmbpPoolSettings(ADDRESS, transport="fabric"))
    refuse.assert_called_once_with(module)
    module.L1Client.assert_not_called()
    helpers.reset_mock()
    assert umbp_pool._connect(UmbpPoolSettings(ADDRESS)) == (
        module,
        module.L1Client.return_value,
    )
    helpers.assert_not_called()


@pytest.mark.parametrize("layout", ["partitioned", "canonical"])
@pytest.mark.parametrize("attributes", [{}, {"NATIVE_L1_FABRIC_VERSION": 4}])
def test_fabric_reads_no_version_attribute_of_the_extension(
    monkeypatch, layout, attributes
):
    # Neither MORI export is read here, with or without a canonical layout:
    # MORI's helper decides, and MORI refuses a named layout it cannot bind.
    module = SimpleNamespace(L1Client=Mock(), **attributes)
    accept = Mock(side_effect=lambda m: m)
    monkeypatch.setattr(umbp_pool, "_load_client_module", lambda: module)
    monkeypatch.setattr(umbp_pool, "_load_native_l1_helpers", lambda: (Mock(), accept))
    settings = UmbpPoolSettings(ADDRESS, transport="fabric", layout=layout)
    assert umbp_pool._connect(settings) == (module, module.L1Client.return_value)
    accept.assert_called_once_with(module)
    module.L1Client.assert_called_once_with(ADDRESS)


@pytest.mark.parametrize(
    "node_id,group",
    [("", "compatible-kv"), ("tray-a", ""), (" ", "compatible-kv"), ("tray-a", " ")],
)
def test_fabric_settings_require_explicit_node_and_compatibility_group(node_id, group):
    with pytest.raises(ValueError, match="node_id.*group"):
        UmbpPoolSettings.from_transfer_config(
            transfer(transport="fabric", node_id=node_id, group=group)
        )


@pytest.mark.parametrize("transport", ["auto", "rdma", ""])
def test_unknown_transport_is_rejected(transport):
    with pytest.raises(ValueError, match="transport"):
        UmbpPoolSettings.from_transfer_config(transfer(transport=transport))


def test_fabric_settings_normalize_transport_and_identifiers():
    settings = UmbpPoolSettings.from_transfer_config(
        transfer(transport=" FABRIC ", node_id=" tray-a ", group=" compatible-kv ")
    )
    assert (settings.transport, settings.node_id, settings.group) == (
        "fabric",
        "tray-a",
        "compatible-kv",
    )


def test_fabric_pool_ids_distinguish_nodes_namespaces_and_dp_tp_ranks():
    pool_ids = set()
    for node in ("tray-a", "tray-b"):
        for namespace in ("atom", "other-engine"):
            settings = UmbpPoolSettings.from_transfer_config(
                transfer(
                    transport="fabric",
                    node_id=node,
                    group="compatible-kv",
                    namespace=namespace,
                )
            )
            for dp in (0, 1):
                config = SimpleNamespace(
                    parallel_config=SimpleNamespace(data_parallel_rank=dp)
                )
                for tp in (0, 1):
                    pool_id = pool_id_for(config, settings, rank=tp)
                    assert pool_id == f"{node}:{namespace}:dp{dp}:tp{tp}"
                    pool_ids.add(pool_id)
    assert len(pool_ids) == 16


def test_ipc_pool_id_keeps_its_existing_namespace_even_with_node_id():
    settings = UmbpPoolSettings.from_transfer_config(
        transfer(transport="ipc", node_id="tray-a", namespace="other-engine")
    )
    config = SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_rank=3))
    assert pool_id_for(config, settings, rank=2) == "other-engine:dp3:tp2"


def test_fabric_group_tracks_format_without_depending_on_local_model_paths():
    config = SimpleNamespace(
        model="/tray-a/model",
        kv_cache_dtype="bf16",
        index_cache_dtype="fp8",
        index_cache_layout=None,
        kv_cache_block_size=128,
        quant_config=SimpleNamespace(online_quant_config_raw={"mode": "fp8"}),
        speculative_config=SimpleNamespace(
            method="mtp",
            model="/tray-a/draft",
            draft_kv_dtype="bf16",
            num_speculative_tokens=2,
        ),
    )
    settings = UmbpPoolSettings(ADDRESS, transport="fabric", group="model-revision")
    expected = share_group_for(config, settings)
    peer = deepcopy(config)
    peer.model = "/tray-b/model"
    peer.speculative_config.model = "/tray-b/draft"
    assert share_group_for(peer, settings) == expected
    assert expected.startswith("model-revision:atom-")
    for field, value in (
        ("kv_cache_dtype", "fp8"),
        ("index_cache_dtype", "fp4"),
        ("index_cache_layout", "opus"),
        ("kv_cache_block_size", 64),
        ("quant_config", SimpleNamespace(online_quant_config_raw=None)),
        ("speculative_config", None),
    ):
        changed = deepcopy(config)
        setattr(changed, field, value)
        assert share_group_for(changed, settings) != expected, field
    for field, value in (
        ("method", "dspark"),
        ("draft_kv_dtype", "fp8"),
        ("num_speculative_tokens", 3),
    ):
        changed = deepcopy(config)
        setattr(changed.speculative_config, field, value)
        assert share_group_for(changed, settings) != expected, field
    # IPC's explicit override remains verbatim, even across these formats.
    ipc = UmbpPoolSettings(ADDRESS, group="model-revision")
    assert share_group_for(config, ipc) == share_group_for(changed, ipc) == ipc.group


def test_pp_parts_share_one_slot_table_but_not_the_dp_store_namespace(monkeypatch):
    from atom.kv_transfer.pool.umbp.connector import UmbpPoolConnectorScheduler

    settings = UmbpPoolSettings(
        ADDRESS, transport="fabric", node_id="tray-p", group="m31-revision"
    )
    config = SimpleNamespace(
        model="m31",
        kv_cache_dtype="fp8",
        index_cache_dtype="fp8",
        index_cache_layout=None,
        kv_cache_block_size=128,
        quant_config=SimpleNamespace(online_quant_config_raw=None),
        speculative_config=None,
        pipeline_parallel_size=4,
        parallel_config=SimpleNamespace(data_parallel_rank=0, pipeline_parallel_rank=0),
        tensor_parallel_size=1,
        hf_config=SimpleNamespace(
            architectures=["MiniMaxM3SparseForConditionalGeneration"]
        ),
        kv_transfer_config=transfer(
            transport="fabric", node_id="tray-p", group="m31-revision"
        ),
    )
    native = Mock()
    monkeypatch.setattr(umbp_pool, "_connect", lambda settings: (None, Mock()))
    monkeypatch.setattr(umbp_pool, "_load_native_l1_helpers", lambda: (native, Mock()))
    block_pool = Mock()
    monkeypatch.setattr(umbp_pool, "make_umbp_block_pool", block_pool)
    names, groups = set(), set()
    for part in range(4):
        config.parallel_config.pipeline_parallel_rank = part
        memory = umbp_pool.make_umbp_pool_memory(config, settings)
        names.add(memory.pool_id)
        groups.add(memory.group)
        assert native.call_args.kwargs == {"part": part, "num_parts": 4}
        conn = UmbpPoolConnectorScheduler(config)
        result = conn.make_block_pool(config, 8)
        assert result is (block_pool.return_value if part == 0 else None)
        memory.close()
    assert len(names) == len(groups) == 1
    assert block_pool.call_count == 1
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "17,17,17,9")
    partitioned = share_group_for(config, settings)
    assert partitioned not in groups
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "15,15,15,15")
    assert share_group_for(config, settings) != partitioned
    # A split ATOM_PP_LAYER_PARTITION resolved counts as one given explicitly.
    monkeypatch.delenv("VLLM_PP_LAYER_PARTITION")
    config.pp_layer_partition = (17, 17, 17, 9)
    assert share_group_for(config, settings) == partitioned
    config.pp_layer_partition = None
    assert share_group_for(config, settings) in groups
    config.pipeline_parallel_size = 1
    assert share_group_for(config, settings) not in groups


@pytest.mark.parametrize("failure", ["ipc", "split", "tp", "pcp"])
def test_pp_rejects_unsupported_pool_topologies(failure):
    from atom.kv_transfer.pool.umbp.connector import _check_supported

    config = SimpleNamespace(
        hf_config=SimpleNamespace(
            architectures=["MiniMaxM3SparseForConditionalGeneration"]
        ),
        pipeline_parallel_size=4,
        tensor_parallel_size=2 if failure == "tp" else 1,
        pcp_group_size=2 if failure == "pcp" else 1,
        kv_transfer_config=transfer(
            transport="ipc" if failure == "ipc" else "fabric",
            node_id="p",
            group="m31",
            share_ratio=0.5 if failure == "split" else 1,
        ),
    )
    with pytest.raises(ValueError):
        _check_supported(config)


def test_pp_open_waits_for_all_parts_and_preserves_real_failures(monkeypatch):
    monkeypatch.setattr(umbp_pool.time, "sleep", lambda seconds: None)
    client = Mock()
    client.open.side_effect = [RuntimeError("pool is not attached and bound"), 8]
    assert umbp_pool._open_pool(client, "pp", 4) == 8
    for message, parts in [("quarantined", 4), ("not attached and bound", 1)]:
        client.open.side_effect = RuntimeError(message)
        with pytest.raises(RuntimeError, match=message):
            umbp_pool._open_pool(client, "pp", parts)


def test_canonical_group_is_independent_of_pp_partition():
    config = SimpleNamespace(
        model="model",
        kv_cache_dtype="nvfp4",
        index_cache_dtype="fp4",
        kv_cache_block_size=128,
        index_cache_layout="plain",
        speculative_config=None,
        quant_config=SimpleNamespace(online_quant_config_raw={}),
        pipeline_parallel_size=1,
    )
    settings = UmbpPoolSettings(
        ADDRESS,
        transport="fabric",
        node_id="node",
        group="revision",
        layout="canonical",
    )
    dp = share_group_for(config, settings)
    config.pipeline_parallel_size = 4
    assert share_group_for(config, settings) == dp
    assert (
        share_group_for(
            config,
            UmbpPoolSettings(
                ADDRESS, transport="fabric", node_id="node", group="revision"
            ),
        )
        != dp
    )
    config.kv_cache_dtype = "bf16"
    assert share_group_for(config, settings) != dp


def test_canonical_adapter_preserves_semantic_fields(fabric_owner):
    from atom.kv_transfer.disaggregation.types import (
        KVTransferTensors,
        PageRegion,
        PageUnitSpec,
    )

    memory, native, _ = fabric_owner()
    memory.layout = "canonical"
    arena = torch.empty(1024, dtype=torch.uint8)
    spec = PageUnitSpec("draft", "scale", 63, 16, "torch.uint8")
    pages = [PageRegion(page_region(arena, 128, 16), unit_spec=spec)]
    memory.bind_transfer_layout(arena, KVTransferTensors(pages=pages), 8)
    assert native.bind_layout.call_args.kwargs == {
        "identities": ['["draft","scale",63,16,"torch.uint8",null]']
    }
    with pytest.raises(ValueError, match="unique"):
        memory.bind_transfer_layout(arena, KVTransferTensors(pages=pages * 2), 8)
    with pytest.raises(ValueError, match="PageUnitSpec"):
        memory.bind_transfer_layout(
            arena, KVTransferTensors(pages=[PageRegion(pages[0].region)]), 8
        )
    with pytest.raises(ValueError, match="semantic PAGE"):
        memory.bind_layout(arena, [pages[0].region], 8)


@pytest.mark.parametrize(
    "extra", [{"layout": "unknown"}, {"layout": "canonical", "transport": "ipc"}]
)
def test_canonical_settings_refuse_unsupported_mode(extra):
    with pytest.raises(ValueError):
        UmbpPoolSettings.from_transfer_config(transfer(**extra))
