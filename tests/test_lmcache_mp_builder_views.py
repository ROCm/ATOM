# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""CPU contracts for attention-builder views consumed by LMCache MP."""

from __future__ import annotations

import ast
import ctypes
import importlib.util
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from atom.kv_transfer.offload.mp.page_views import _build_cache_views
from atom.model_ops.attentions.mha_kv_pool import MhaKvPool
from atom.model_ops.attentions.mla_kv_pool import MlaKvPool
from atom.model_ops.attentions.pool_layout.entry_arena import EntryField
from atom.utils.tbo import NUM_TBO_UBATCHES, UBatchSlice

_MISSING = object()
_REPO_ROOT = Path(__file__).parents[1]


def _module(name: str, **attributes):
    module = types.ModuleType(name)
    for attribute, value in attributes.items():
        setattr(module, attribute, value)
    return module


@contextmanager
def _temporary_modules(replacements):
    previous = {name: sys.modules.get(name, _MISSING) for name in replacements}
    sys.modules.update(replacements)
    try:
        yield
    finally:
        for name, module in previous.items():
            if module is _MISSING:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def _load_source_module(module_name: str, relative_path: str, replacements):
    path = _REPO_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with _temporary_modules(replacements):
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        finally:
            sys.modules.pop(module_name, None)
    return module


def _builder_bases():
    class AttentionBackend:
        pass

    class CommonAttentionBuilder:
        pass

    return _module(
        "atom.model_ops.attentions.backends",
        PERSISTENT_WORK_BUFFERS=(),
        AttentionBackend=AttentionBackend,
        CommonAttentionBuilder=CommonAttentionBuilder,
    )


def _sub_pool_module():
    return _module(
        "atom.model_ops.attentions.pool_layout.sub_pool_spec",
        SubPoolSpec=type("SubPoolSpec", (), {}),
        page_pool=lambda size: size,
    )


@pytest.fixture(scope="module")
def mha_export_method():
    # Execute only the shipped exporter: importing the full backend requires a
    # GPU AITER build, while this PAGE-view contract is plain torch geometry.
    source = _REPO_ROOT / "atom/model_ops/attentions/aiter_attention.py"
    module = ast.parse(source.read_text())
    builder = next(
        node
        for node in module.body
        if isinstance(node, ast.ClassDef)
        and node.name == "AiterAttentionMetadataBuilder"
    )
    method = next(
        node
        for node in builder.body
        if isinstance(node, ast.FunctionDef) and node.name == "get_kv_transfer_tensors"
    )
    namespace = {
        "INDEX_ROWS": "index",
        "ASM_PAGE_SIZE": 16,
        "_is_indexed_sparse_attention": lambda module: False,
    }
    exec(  # noqa: S102 -- execute the local exporter under the CPU fixture
        compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"),
        namespace,
    )
    return namespace["get_kv_transfer_tensors"]


@pytest.fixture(scope="module")
def mla_builder_cls():
    def noop(*args, **kwargs):
        return None

    aiter = _module(
        "aiter",
        decode_update_mla_metadata_v1=noop,
        get_mla_metadata_info_v1=noop,
        get_mla_metadata_v1=noop,
        dtypes=SimpleNamespace(d_dtypes={"fp8": torch.uint8}),
    )
    aiter.__path__ = []
    replacements = {
        "aiter": aiter,
        "aiter.ops.attention": _module(
            "aiter.ops.attention",
            get_mla_decode_fwd_max_splits=noop,
            get_mla_decode_shape_support=noop,
        ),
        "triton": _module("triton", next_power_of_2=lambda value: value),
        "atom.distributed.dcp_utils": _module(
            "atom.distributed.dcp_utils",
            NONPS_MAX_Q_ROWS=32768,
            get_dcp_rank=lambda: 0,
            get_dcp_world_size=lambda: 1,
            mla_dcp_decode_is_persistent=lambda *args, **kwargs: False,
            mla_dcp_sparse_prefill_is_persistent=lambda *args, **kwargs: False,
            mla_dcp_sparse_prefill_uses_nonps=lambda *args, **kwargs: False,
        ),
        "atom.distributed.pcp_utils": _module(
            "atom.distributed.pcp_utils",
            get_pcp_rank=lambda: 0,
            get_pcp_world_size=lambda: 1,
            pcp_is_enabled=lambda: False,
            pcp_owned_rows_by_request=noop,
            pcp_pad_dense=noop,
            pcp_pad_len=noop,
            pcp_round_robin_query_indices=noop,
        ),
        "atom.model_engine.scheduler": _module(
            "atom.model_engine.scheduler", ScheduledBatch=type("ScheduledBatch", (), {})
        ),
        "atom.model_ops.attention_mla": _module(
            "atom.model_ops.attention_mla",
            _MLA_SPLIT_BUDGET_AUTO=-1,
            MLAAttention=type("MLAAttention", (), {}),
            mla_dcp_kernel_num_heads=noop,
            mla_dcp_persistent_width=lambda *args, **kwargs: None,
            mla_dcp_sparse_prefill_num_heads=noop,
            mla_dense_min_query_heads=lambda atom_config, num_heads, dcp_world_size: 16,
            mla_kernel_num_heads=lambda num_heads, min_heads=16: (
                min_heads
                if num_heads <= min_heads
                else max(16, -(-num_heads // 16) * 16)
            ),
        ),
        "atom.model_ops.glm5_next.geometry": _module(
            "atom.model_ops.glm5_next.geometry",
            effective_kpool_size=noop,
            pool_plane_width=noop,
            topk_output_width=noop,
        ),
        "atom.utils": _module(
            "atom.utils",
            CpuGpuBuffer=type("CpuGpuBuffer", (), {}),
            envs=SimpleNamespace(
                ATOM_MLA_PAGE_SIZE=1,
                ATOM_USE_TRITON_MLA=False,
                ATOM_USE_TRITON_MLA_SHUFFLE_KV=False,
                ATOM_MLA_KV_SHUFFLED=False,
                ATOM_MLA_SPARSE_MTP_PLAN_REUSE=False,
            ),
            upload_numpy=noop,
        ),
        "atom.utils.block_convert": _module(
            "atom.utils.block_convert",
            decompose_slots_triton=noop,
            kv_indices_generate_triton=noop,
            mla_draft_kv_write_slots=noop,
            mtp_prepare_decode_mla_kernel=noop,
        ),
        "atom.utils.block_tables": _module(
            "atom.utils.block_tables", block_table_state=noop
        ),
        "atom.utils.tbo": _module(
            "atom.utils.tbo", NUM_TBO_UBATCHES=NUM_TBO_UBATCHES, UBatchSlice=UBatchSlice
        ),
        "atom.utils.forward_context": _module(
            "atom.utils.forward_context",
            AttentionMetaData=type("AttentionMetaData", (), {}),
            Context=type("Context", (), {}),
            get_forward_context=noop,
        ),
        "atom.model_ops.fp4_mqa_ragged_metadata": _module(
            "atom.model_ops.fp4_mqa_ragged_metadata", Fp4MqaRaggedMetadata=noop
        ),
        "atom.model_ops.indexer": _module(
            "atom.model_ops.indexer",
            ConcatKeys=noop,
            RowSplit=noop,
            Fp4LaunchStorages=noop,
            IndexRows=object,
            concat_rows=noop,
            fp4_rows=noop,
            fp8_rows=noop,
            packed_concat_rows=noop,
        ),
        "atom.model_ops.indexer.workspace": _module(
            "atom.model_ops.indexer.workspace",
            ConcatKeyWorkspace=noop,
            ConcatPass=noop,
            DcpGather=noop,
            aligned_spans=noop,
            concat_passes=noop,
            dcp_gather_index=noop,
        ),
        "atom.model_ops.indexer.schedule": _module(
            "atom.model_ops.indexer.schedule", any_layer_skips_index_topk=noop
        ),
        "atom.model_ops.attentions.sparse_mla_head_groups": _module(
            "atom.model_ops.attentions.sparse_mla_head_groups",
            HEADS=128,
            DECODE_TEMPLATE_MAX_ROWS=256,
            DecodeHeadSplit=noop,
            SparsePrefillHeadGroups=noop,
            sparse_prefill_kv_granularity=noop,
        ),
        "atom.model_ops.attentions.selection_pack": _module(
            "atom.model_ops.attentions.selection_pack", pack_row_selections=noop
        ),
        "atom.model_ops.attentions.backends": _builder_bases(),
        "atom.model_ops.attentions.pool_layout.sub_pool_spec": _sub_pool_module(),
    }
    module = _load_source_module(
        "atom.model_ops.attentions._test_lmcache_mp_aiter_mla",
        "atom/model_ops/attentions/aiter_mla.py",
        replacements,
    )
    return module.AiterMLAMetadataBuilder


def _assert_region_view_geometry(transfer):
    assert len(transfer.block_regions) == len(transfer.block_tensor_views)
    for region, view in zip(
        transfer.block_regions, transfer.block_tensor_views, strict=True
    ):
        assert view.ndim == 3
        assert view.is_contiguous()
        assert view.data_ptr() == region.base_addr
        assert view[0].numel() * view.element_size() == region.unit_bytes
        assert view.numel() * view.element_size() == region.total_bytes


def test_minimax_m3_builder_publishes_gqa_and_index_views_without_tp_collapse(
    mha_export_method,
):
    num_blocks = 3
    pool = MhaKvPool(
        layers=2,
        block_size=128,
        num_kv_heads=1,
        head_dim=128,
        kv_dtype=torch.float8_e4m3fnuz,
        extra_fields=(EntryField("index", 1, (128 * 128,), torch.uint8),),
    )
    pool.allocate(num_blocks, "cpu")
    layers = [type("Layer", (), {"layer_num": n})() for n in range(2)]
    builder = SimpleNamespace(
        kv_pools={"gqa4": pool},
        # Both layers' KV and the first one's indexer keys (128 FP8 a token).
        pool_rows={"gqa4": dict(zip(layers, range(2))), "index": {layers[0]: 0}},
        block_size=128,
        block_ratio=1,
        _index_cache_spec=lambda entry_tokens: SimpleNamespace(
            view_dtype=torch.float8_e4m3fnuz, view_shape=(-1, 128, 128)
        ),
    )

    transfer = mha_export_method(builder)
    transfer.set_block_count(num_blocks)

    assert transfer.tp_replication_factor == 1
    assert len(transfer.block_regions) == 4 * 2 + 1
    # Every KV unit is one head-major run of the rank's one head; the indexer
    # keys are the same on every rank.
    assert [page.head_major_runs for page in transfer.pages] == [
        (1, (128 * 128,))
    ] * 4 + [(1, (128 * 4,))] * 4 + [None]
    index = transfer.pages[-1].unit_spec
    assert (index.layer, index.dim, index.dtype) == (0, 128, "torch.float8_e4m3fnuz")
    assert all(
        region.semantic_role.startswith("mha.gqa4.")
        for region in transfer.block_regions
    )
    assert all(
        view.shape[:2] == (num_blocks, 1) for view in transfer.block_tensor_views
    )
    _assert_region_view_geometry(transfer)
    cache_views = _build_cache_views(transfer, num_blocks=num_blocks)
    assert len(cache_views.tensors) == len(transfer.block_regions)

    transfer.block_tensor_views[-1][1].fill_(7)
    assert torch.all(pool.field_view("index", 0, torch.uint8, (num_blocks, -1))[1] == 7)


@pytest.mark.parametrize("index_layers,index_rows", [(0, 0), (2, 2), (1, 1)])
def test_mla_builder_publishes_latent_and_index_views(
    mla_builder_cls, index_layers, index_rows
):
    # A real pool covers dense, sparse, and compact/pooled index layouts. The
    # runner no longer owns kv_cache/index_cache after the pool refactor.
    runner = SimpleNamespace(
        config=SimpleNamespace(tensor_parallel_size=8),
    )
    pool = MlaKvPool(
        layers=2,
        block_size=2,
        entry_dim=7,
        kv_dtype=torch.float16,
        index_layers=index_layers,
        index_rows_per_block=index_rows,
        index_dim=3,
        index_dtype=torch.uint8,
    )
    pool.allocate(2, "cpu")
    builder = mla_builder_cls.__new__(mla_builder_cls)
    builder.model_runner = runner
    builder.kv_pool = pool

    transfer = builder.get_kv_transfer_tensors()
    # ModelRunner fixes the scheduler id space after all contributors publish.
    assert transfer.num_blocks == 0
    transfer.set_block_count(2)

    # Published as block-major bytes, like every other backend: one fp16
    # [2 rows, 7] block is 28 bytes, one index block index_rows * 3.
    assert all(view.dtype == torch.uint8 for view in transfer.block_tensor_views)
    assert [tuple(view.shape) for view in transfer.block_tensor_views] == [
        (2, 1, 28),
        (2, 1, 28),
    ] + [(2, 1, index_rows * 3)] * index_layers
    # Main's DCP transfer contract intentionally collapses physical rows into
    # transport roles. MP still keeps them distinct through the plane index in
    # each tensor key (``page.<index>.<role>``).
    assert [region.semantic_role for region in transfer.block_regions] == [
        "mla.kv",
        "mla.kv",
    ] + ["dsa.index_cache"] * index_layers
    assert transfer.block_region_consumer_indices is None
    assert transfer.tp_replication_factor == 8
    _assert_region_view_geometry(transfer)
    cache_views = _build_cache_views(transfer, num_blocks=2)
    # Arena alignment padding is allocated but is not cache payload.
    assert cache_views.bytes_per_block == 2 * 2 * 7 * 2 + index_layers * index_rows * 3
    # Transfer writes must update the allocation used by attention kernels.
    transfer.block_tensor_views[0][1].fill_(7)
    assert torch.all(pool.layer("kv", 0)[1].view(torch.uint8) == 7)


@pytest.mark.parametrize("opus", [False, True])
@pytest.mark.parametrize("dcp", [1, 8])
def test_mla_builder_publishes_fp4_index_scale_plane_to_lmcache_mp(
    mla_builder_cls, opus, dcp
):
    # The FP4 sparse indexer keeps packed E2M1 and its e8m0 exponents as two
    # planes. `lmcache_mp` groups regions by per-block shape and copies whole
    # blocks, so the scale plane is published as one more region per layer and
    # both planes round-trip. 64 rows is the block size FP4 requires.
    runner = SimpleNamespace(
        config=SimpleNamespace(
            tensor_parallel_size=8,
            decode_context_parallel_size=dcp,
            kv_transfer_config={"kv_connector": "lmcache_mp"},
        ),
    )
    pool = MlaKvPool(
        layers=2,
        block_size=64,
        entry_dim=7,
        kv_dtype=torch.float16,
        index_layers=2,
        index_rows_per_block=64,
        index_head_dim=128,
        index_fp4=True,
        index_layout="mfma" if opus else "preshuffle",
    )
    pool.allocate(2, "cpu")
    builder = mla_builder_cls.__new__(mla_builder_cls)
    builder.model_runner = runner
    builder.kv_pool = pool
    builder._indexer_fp4 = True

    transfer = builder.get_kv_transfer_tensors()
    transfer.set_block_count(2)

    # One 128-dim index block: 1 K-tile of 4 x 64 x 16 packed bytes, plus
    # 4 x 64 e8m0 exponent bytes.
    kv_bytes = 64 * 7 * 2
    assert [tuple(view.shape) for view in transfer.block_tensor_views] == [
        (2, 1, kv_bytes),
        (2, 1, kv_bytes),
        (2, 1, 4096),
        (2, 1, 4096),
        (2, 1, 256),
        (2, 1, 256),
    ]
    assert [region.semantic_role for region in transfer.block_regions] == [
        "mla.kv",
        "mla.kv",
        "dsa.index_cache",
        "dsa.index_cache",
        "dsa.index_scale",
        "dsa.index_scale",
    ]
    assert transfer.tp_replication_factor == (8 if dcp == 1 else 1)
    _assert_region_view_geometry(transfer)
    cache_views = _build_cache_views(transfer, num_blocks=2)
    assert cache_views.bytes_per_block == 2 * kv_bytes + 2 * 4096 + 2 * 256
    # A restore into the scale region lands in the plane the indexer reads.
    transfer.block_tensor_views[5][1].fill_(3)
    assert torch.all(pool.layer("index_scale", 1)[1] == 3)
    assert torch.all(pool.layer("index_scale", 1)[0] == 0)
    # Whole-block save/restore preserves the physical permutation, including
    # scales, and can relocate a prefix to different PAGE ids.
    regions = pool.region_tensors()
    for i, view in enumerate(cache_views.tensors.values()):
        pattern = (torch.arange(view[0].numel()) + 17 * i).to(torch.uint8)
        view[0].copy_(pattern.view_as(view[0]))
        saved = view[0].clone()
        view[1].copy_(saved)
        physical = regions[i][1][1].view(torch.uint8).flatten()
        torch.testing.assert_close(physical, saved.flatten(), rtol=0, atol=0)


def _fp4_gate_builder(cls, kv_transfer_config, *, hf_config=None, layout="preshuffle"):
    """An FP4 builder whose pool is a sentinel: reaching it means the gate let
    the call through (`AttributeError`), a refusal is `NotImplementedError`."""
    builder = cls.__new__(cls)
    builder.model_runner = SimpleNamespace(
        config=SimpleNamespace(
            kv_transfer_config=kv_transfer_config,
            hf_config=hf_config,
            index_cache_layout=layout,
        )
    )
    builder.kv_pool = object()
    builder._indexer_fp4 = True
    return builder


_MOONCAKE_PRODUCER = {"kv_connector": "mooncake", "kv_role": "kv_producer"}
_HYBRID_HF = SimpleNamespace(compress_ratios=[1, 2], architectures=[])
_M3_HF = SimpleNamespace(model_type="minimax_m3", architectures=[])


@pytest.mark.parametrize(
    "kv_transfer_config",
    [
        pytest.param(_MOONCAKE_PRODUCER, id="mooncake"),
        pytest.param(
            {"kv_connector": "mooncake", "kv_role": "kv_consumer"}, id="consumer"
        ),
        pytest.param(
            {
                "kv_connector": "multi",
                "connectors": [
                    _MOONCAKE_PRODUCER,
                    {"kv_connector": "mooncake_store", "kv_role": "offload"},
                ],
            },
            id="multi-mooncake-store",
        ),
    ],
)
def test_fp4_index_gate_serves_mooncake_pd(mla_builder_cls, kv_transfer_config):
    """Mooncake places the FP4 scale plane by role, so its P/D is not refused."""
    builder = _fp4_gate_builder(mla_builder_cls, kv_transfer_config)
    with pytest.raises(AttributeError):
        builder.get_kv_transfer_tensors()


@pytest.mark.parametrize(
    "kv_transfer_config,hf_config",
    [
        pytest.param({"kv_connector": "moriio"}, None, id="moriio"),
        pytest.param({"kv_connector": "lmcache_offload"}, _HYBRID_HF, id="hybrid"),
        pytest.param({"kv_connector": "lmcache_offload"}, _M3_HF, id="m3"),
        pytest.param(
            {
                "kv_connector": "multi",
                "connectors": [
                    _MOONCAKE_PRODUCER,
                    {"kv_connector": "lmcache_offload", "kv_role": "offload"},
                ],
            },
            _HYBRID_HF,
            id="mooncake-beside-hybrid-offload",
        ),
    ],
)
def test_fp4_index_gate_still_refuses_single_index_region_readers(
    mla_builder_cls, kv_transfer_config, hf_config
):
    builder = _fp4_gate_builder(
        mla_builder_cls, kv_transfer_config, hf_config=hf_config
    )
    with pytest.raises(NotImplementedError, match="region map"):
        builder.get_kv_transfer_tensors()


def test_fp4_index_gate_refuses_mooncake_for_the_mfma_layout(mla_builder_cls):
    """Mooncake P/D stages only the PRESHUFFLE planes; MFMA is refused."""
    builder = _fp4_gate_builder(mla_builder_cls, _MOONCAKE_PRODUCER, layout="mfma")
    with pytest.raises(NotImplementedError, match="region map"):
        builder.get_kv_transfer_tensors()


def _host_bytes(address: int, num_bytes: int) -> torch.Tensor:
    return torch.frombuffer(
        (ctypes.c_uint8 * num_bytes).from_address(address), dtype=torch.uint8
    )


def test_mla_builder_stages_fp4_index_planes_for_a_mooncake_dcp_consumer(
    mla_builder_cls, monkeypatch
):
    """The last PP stage of a 4-layer target with one MTP layer (both own an
    indexer) publishes its FP4 data planes as `dsa.index_cache` and its e8m0
    planes as `dsa.index_scale`, numbers both on the consumer's full region
    list, and gathers each plane of each layer for a DCP consumer."""
    from atom.kv_transfer.disaggregation.index_staging import (
        gather_dcp_fp4_index_pages,
    )
    from atom.kv_transfer.disaggregation.sharded_transfer import build_dcp_shard_plan
    from atom.model_ops.sparse_indexer_fp4 import fp4_index_row_byte_offsets

    # PP2 stage 1 of 4 target layers: layers 2, 3 and the MTP layer 4.
    pp_group = SimpleNamespace(rank_in_group=1, world_size=2, is_last_rank=True)
    parallel_state = _module("aiter.dist.parallel_state", get_pp_group=lambda: pp_group)
    monkeypatch.setitem(sys.modules, "aiter", _module("aiter", __path__=[]))
    monkeypatch.setitem(sys.modules, "aiter.dist", _module("aiter.dist", __path__=[]))
    monkeypatch.setitem(sys.modules, "aiter.dist.parallel_state", parallel_state)
    monkeypatch.setitem(
        sys.modules,
        "atom.models.utils",
        _module("atom.models.utils", get_pp_indices=lambda layers, rank, size: (2, 4)),
    )
    runner = SimpleNamespace(
        config=SimpleNamespace(
            tensor_parallel_size=1,
            decode_context_parallel_size=1,
            kv_transfer_config={**_MOONCAKE_PRODUCER, "num_worker_threads": 1},
            kv_cache_block_size=64,
            index_cache_layout="preshuffle",
            hf_config=SimpleNamespace(num_hidden_layers=4, index_head_dim=128),
        ),
        index_cache_layer_ids=(2, 3, 4),
    )
    pool = MlaKvPool(
        layers=3,
        block_size=64,
        entry_dim=7,
        kv_dtype=torch.float16,
        index_layers=3,
        index_rows_per_block=64,
        index_head_dim=128,
        index_fp4=True,
        index_layout="preshuffle",
    )
    num_blocks = 6
    pool.allocate(num_blocks, "cpu")
    for plane in ("index", "index_scale"):
        field = pool.field(plane)
        field.copy_(torch.randint(0, 256, field.shape, dtype=torch.uint8))
    builder = mla_builder_cls.__new__(mla_builder_cls)
    builder.model_runner = runner
    builder.kv_pool = pool
    builder._indexer_fp4 = True
    builder.dcp_world_size = 1
    builder._index_cache_layout = lambda: ((2, 3, 4), (0, 1, 2, 3, 4))
    builder._global_num_draft_layers = lambda: 1
    builder._local_draft_rows = lambda: 1

    transfer = builder.get_kv_transfer_tensors()
    transfer.set_block_count(num_blocks)

    assert [region.semantic_role for region in transfer.block_regions] == [
        "mla.kv"
    ] * 3 + ["dsa.index_cache"] * 3 + ["dsa.index_scale"] * 3
    # Consumer (PP1): 5 KV rows, then 5 index data planes, then 5 scale planes.
    assert transfer.block_region_consumer_indices == [2, 3, 4, 7, 8, 9, 12, 13, 14]
    assert transfer.tp_replication_factor == 1
    tables = fp4_index_row_byte_offsets(128)
    slot_bytes = transfer.index_staging_region.unit_bytes
    for dcp_rank in range(4):
        plan = build_dcp_shard_plan(
            [5, 1, 3, 0, 4], block_size=64, dcp_size=4, dcp_rank=dcp_rank
        )
        indices = transfer.prepare_sharded_index(plan)
        for region_idx in range(3, 9):
            is_scale = region_idx >= 6
            source = pool.layer("index_scale" if is_scale else "index", region_idx % 3)
            base, pages = transfer.gather_sharded_index(region_idx, indices, 0)
            want = torch.zeros(slot_bytes, dtype=torch.uint8)
            assert pages == gather_dcp_fp4_index_pages(
                source, want, indices, tables[is_scale]
            )
            block_bytes = source[0].numel()
            num_bytes = pages * block_bytes
            assert base == transfer.index_staging_region.base_addr
            assert torch.equal(_host_bytes(base, num_bytes), want[:num_bytes])
    with pytest.raises(IndexError):
        transfer.gather_sharded_index(9, indices, 0)
