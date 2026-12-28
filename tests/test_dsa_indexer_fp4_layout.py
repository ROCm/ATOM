# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU byte contracts for the production DCP FP4 metadata and staging path."""

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from atom.model_ops.attentions.mla_kv_pool import MlaKvPool
from atom.model_ops.indexer.layout import fp4_scale_byte
from atom.model_ops.sparse_indexer_fp4 import fp4_index_scale_rows


def _pool(layout, block=64):
    return MlaKvPool(
        layers=1,
        block_size=block,
        entry_dim=576,
        kv_dtype=torch.bfloat16,
        index_layers=1,
        index_rows_per_block=block,
        index_head_dim=128,
        index_fp4=True,
        index_layout=layout,
    )


@pytest.fixture
def staging():
    root = Path(__file__).parents[1] / "atom/model_ops"
    namespace = {
        "torch": torch,
        "np": np,
        "MFMA": "mfma",
        "PRESHUFFLE": "preshuffle",
        "fp4_scale_byte": fp4_scale_byte,
        "fp4_index_scale_rows": fp4_index_scale_rows,
        "upload_numpy": lambda values, device: torch.from_numpy(values.copy()).to(
            device
        ),
    }
    for filename, names in (
        (
            "attentions/aiter_mla.py",
            {"_build_dcp_indexer_fp4_prefill_meta", "_build_dcp_indexer_prefill_meta"},
        ),
        ("indexer/indexer_forward.py", {"_dcp_stage_indexer_fp4_prefill"}),
    ):
        path = root / filename
        functions = [
            n
            for n in ast.walk(ast.parse(path.read_text()))
            if isinstance(n, ast.FunctionDef) and n.name in names
        ]
        assert {n.name for n in functions} == names
        exec(  # noqa: S102 -- runs production host bodies without GPU imports
            compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"),
            namespace,
        )
    return namespace


@pytest.mark.parametrize("layout", ["mfma", "preshuffle"])
@pytest.mark.parametrize("world", [2, 8])
@pytest.mark.parametrize("interleave", [1, 16])
def test_builder_and_staging_preserve_bytes_across_batches(
    monkeypatch, staging, layout, world, interleave
):
    generator = torch.Generator().manual_seed(91)
    data = [
        torch.randint(256, (12, 64, 64), dtype=torch.uint8, generator=generator)
        for _ in range(world)
    ]
    scales = [
        torch.randint(256, (12, 64, 4), dtype=torch.uint8, generator=generator)
        for _ in range(world)
    ]
    swizzle = (torch.arange(64) % 16) * 4 + torch.arange(64) // 16
    cache = data[0].reshape(12, 64, 4, 16).permute(0, 2, 1, 3).contiguous()
    if layout == "mfma":
        scale_cache = (
            scales[0]
            .reshape(12, 2, 32, 2, 2)
            .permute(0, 4, 2, 3, 1)
            .contiguous()
            .reshape(12, 2, 32, 4)
        )
    else:
        cache = cache.unsqueeze(1)
        scale_cache = torch.empty(12, 1, 4, 64, dtype=torch.uint8)
        scale_cache[:, 0, :, swizzle] = scales[0].transpose(1, 2)
    pool = _pool(layout)
    pool.allocate(12, "cpu")
    allocated_cache = pool.layer("index", 0)
    allocated_scale = pool.layer("index_scale", 0)
    assert allocated_cache.dtype == allocated_scale.dtype == torch.uint8
    allocated_cache.copy_(cache)
    allocated_scale.copy_(scale_cache)
    cache, scale_cache = allocated_cache, allocated_scale
    builder = SimpleNamespace(
        model_runner=SimpleNamespace(block_size=64),
        device="cpu",
        block_table_cols=4,
        _fp4_stage_rows=False,
    )
    meta = SimpleNamespace()
    previous = None
    for lengths in (np.array([139, 17, 0]), np.array([0, 0, 0]), np.array([65, 1, 34])):
        lpad = -(-lengths // (world * interleave)) * interleave
        cu_pad, g_cu = np.r_[0, lpad.cumsum()], np.r_[0, lengths.cumsum()]
        table = np.array([[7, 3, 0, 0], [11, 2, 9, 0], [5, 1, 0, 0]], dtype=np.int32)
        staging["_build_dcp_indexer_fp4_prefill_meta"](
            builder, meta, 3, lpad, cu_pad, g_cu, lengths, table, layout
        )
        if layout == "mfma":
            assert meta.dcp_indexer_fp4_read_scale_at is not previous
            previous = meta.dcp_indexer_fp4_read_scale_at
            for side in ("read", "stage"):
                for part in ("page", "row", "scale_at"):
                    assert (
                        getattr(meta, f"dcp_indexer_fp4_{side}_{part}").dtype
                        == torch.int64
                    )
        read = torch.as_tensor(
            np.concatenate(
                [
                    table[b, np.arange(n) // 64] * 64 + np.arange(n) % 64
                    for b, n in enumerate(lpad)
                ]
            )
        )
        peer_data = [plane.reshape(-1, 64)[read] for plane in data]
        peer_scales = [plane.reshape(-1, 4)[read] for plane in scales]
        peers = (
            [torch.cat((d, s), 1) for d, s in zip(peer_data, peer_scales)]
            if layout == "mfma"
            else None
        )
        order, destinations, wanted_data, wanted_scales = [], [], [], []
        first_page = 0
        for b, length in enumerate(lengths):
            for pos in range(length):
                rank = (pos // interleave) % world
                local = (pos // (world * interleave)) * interleave + pos % interleave
                slot = int(table[b, local // 64]) * 64 + local % 64
                order.append(rank * int(cu_pad[-1]) + int(cu_pad[b]) + local)
                destinations.append(first_page * 64 + pos)
                wanted_data.append(data[rank].reshape(-1, 64)[slot])
                wanted_scales.append(scales[rank].reshape(-1, 4)[slot])
            first_page += -(-length // 64)
        meta.dcp_indexer_gather_index = torch.tensor(order, dtype=torch.int64)
        calls = []

        def gather(
            values,
            dim,
            peers=peers,
            peer_data=peer_data,
            peer_scales=peer_scales,
            calls=calls,
        ):
            assert values.dtype == torch.uint8 and dim == 0
            if layout == "mfma":
                inputs = peers
            elif not calls:
                inputs = [p.reshape(-1, 1, 4, 16) for p in peer_data]
            else:
                inputs = [p.reshape(-1, 1, 4) for p in peer_scales]
            assert torch.equal(values, inputs[0])
            calls.append(values)
            return torch.cat(inputs, dim=0)

        staging["get_dcp_group"] = lambda: SimpleNamespace(all_gather=gather)
        with monkeypatch.context() as guard:
            guard.setitem(
                staging,
                "fp4_scale_byte",
                lambda *a: pytest.fail("layer rebuilt scale indices"),
            )
            result, result_scale = staging["_dcp_stage_indexer_fp4_prefill"](
                cache, scale_cache, meta, layout
            )
        assert len(calls) == (1 if layout == "mfma" else 2)
        if layout == "preshuffle":
            result = result[:, 0]
            result_scale = result_scale[:, 0, :, swizzle].transpose(1, 2)
        else:
            result_scale = (
                result_scale.reshape(first_page, 2, 32, 2, 2)
                .permute(0, 4, 2, 3, 1)
                .contiguous()
                .reshape(first_page, 64, 4)
            )
        result = result.permute(0, 2, 1, 3).reshape(first_page, 64, 64)
        expected_data = torch.zeros(first_page * 64, 64, dtype=torch.uint8)
        expected_scale = torch.zeros(first_page * 64, 4, dtype=torch.uint8)
        if destinations:
            expected_data[destinations] = torch.stack(wanted_data)
            expected_scale[destinations] = torch.stack(wanted_scales)
        assert result.dtype == result_scale.dtype == torch.uint8
        assert torch.equal(result.reshape(-1, 64), expected_data)
        assert torch.equal(result_scale.reshape(-1, 4), expected_scale)


@pytest.mark.parametrize("layout", ["mfma", "preshuffle"])
def test_prefill_builder_passes_the_active_layout(staging, layout):
    seen = []
    builder = SimpleNamespace(
        model_runner=SimpleNamespace(
            config=SimpleNamespace(index_cache_layout=layout),
            forward_vars={"prefill_block_tables": SimpleNamespace(np=np.zeros((1, 1)))},
        ),
        _indexer_fp4=True,
        _dcp_shard_lengths=lambda *a: (
            np.array([0, 1]),
            np.array([1]),
            np.array([1]),
            np.array([0, 1]),
        ),
        _dcp_gathers=lambda *a: [(1, object(), object())],
        _build_dcp_indexer_fp4_prefill_meta=lambda *args: seen.append(args),
    )
    staging["_build_dcp_indexer_prefill_meta"](
        builder, SimpleNamespace(), 1, "prefill_"
    )
    assert seen[0][-1] == layout


@pytest.mark.parametrize("block", [64, 128])
@pytest.mark.parametrize("backend", ["aiter_mla", "kimi_mla_gdn_attn"])
def test_native_bindings_keep_mfma_allocator_byte_types(backend, block):
    from atom.config import KVCacheTensor
    from atom.model_ops.sparse_indexer_fp4 import fp4_index_groups

    path = Path(__file__).parents[1] / "atom/model_ops/attentions" / f"{backend}.py"
    bind = next(
        node
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.FunctionDef) and node.name == "build_kv_cache_tensor"
    )
    namespace = {"MLA_ROWS": "mla", "fp4_index_groups": fp4_index_groups}
    exec(  # noqa: S102 -- runs production binding without GPU backend imports
        compile(ast.Module(body=[bind], type_ignores=[]), str(path), "exec"), namespace
    )
    pool = _pool("mfma", block)
    pool.allocate(3, "cpu")
    module = torch.nn.Module()
    module.layer_num, module.use_mla, module.base_attention = 5, True, object()
    module.indexer = SimpleNamespace(
        _indexer_fp4=True, k_cache=SimpleNamespace(kv_cache=[None])
    )
    builder = SimpleNamespace(
        model_runner=SimpleNamespace(
            config=SimpleNamespace(max_model_len=192),
            has_mla_indexer=True,
            index_cache_layer_map={5: 0},
        ),
        pool_rows={"mla": {module: 0}},
        _module_kinds=lambda _: ("mla",),
        _indexer_fp4=True,
        kv_pool=pool,
        kv_format=None,
    )
    record = namespace["build_kv_cache_tensor"](builder, module)
    assert isinstance(record, KVCacheTensor)
    cache = module.indexer.k_cache
    for field, bound, published in (
        ("index", cache.kv_cache[0], record.index_cache),
        ("index_scale", cache.kv_cache_scale, record.index_scale),
    ):
        allocated = pool.layer(field, 0)
        assert bound.dtype == published.dtype == torch.uint8
        assert bound.data_ptr() == published.data_ptr() == allocated.data_ptr()
        # What moves blocks sees blocks; the kernels see their 64-row groups.
        assert published.shape == allocated.shape and allocated.shape[0] == 3
        assert bound.shape == (3 * block // 64, *allocated.shape[-3:])
        assert bound.is_contiguous()


@pytest.mark.parametrize("page", [0, 1, 2, 7, 1024, 33554431])
def test_mfma_scale_offsets_are_page_local(page):
    rows, chunks = torch.arange(64)[:, None], torch.arange(4)
    offsets = fp4_scale_byte(page * 64 + rows, chunks)
    assert torch.equal(offsets, page * 256 + fp4_scale_byte(rows, chunks))
    assert torch.equal(offsets.flatten().sort().values, torch.arange(256) + page * 256)


@pytest.mark.parametrize(
    "layout, row_of, supported, fused",
    [
        ("mfma", torch.zeros(64, dtype=torch.int32), True, True),
        ("mfma", None, True, False),  # ATOM_DCP_FP4_INDEX_STAGE_FUSED off
        ("mfma", torch.zeros(64, dtype=torch.int32), False, False),
        ("preshuffle", torch.zeros(64, dtype=torch.int32), True, False),
    ],
)
def test_prefill_index_cache_takes_the_fused_staging_only_where_it_applies(
    monkeypatch, layout, row_of, supported, fused
):
    """`_index_cache` stages a DCP prefill's FP4 keys through `fp4_stage` when
    the builder published `dcp_indexer_fp4_stage_row_of` and the planes are
    the OPUS ones, else through the reference staging."""
    from aiter_stub import atom_under_stubs

    with atom_under_stubs() as load:
        forward = load("atom.model_ops.indexer.indexer_forward")
    calls = []
    for name, value in {
        "IndexCache": lambda *a: a,
        "get_current_atom_config": lambda: SimpleNamespace(kv_cache_block_size=64),
        "get_dcp_world_size": lambda: 8,
        "fp4_stage": SimpleNamespace(supports=lambda *a: supported),
        "_dcp_stage_indexer_fp4_mfma_fused": lambda *a: calls.append("fused")
        or ("k", "s"),
        "_dcp_stage_indexer_fp4_prefill": lambda *a: calls.append("reference")
        or ("k", "s"),
    }.items():
        monkeypatch.setattr(forward, name, value)
    indexer = SimpleNamespace(
        _indexer_fp4=True,
        k_cache=SimpleNamespace(kv_cache_scale="scales"),
        _index_cache_layout=layout,
    )
    meta = SimpleNamespace(dcp_indexer_fp4_stage_row_of=row_of)
    assert forward._index_cache(indexer, "keys", meta, True) == (
        "k",
        "s",
        64,
        layout,
    )
    assert calls == ["fused" if fused else "reference"]


@pytest.mark.parametrize(
    "flag, layout, want",
    [("1", "mfma", True), ("0", "mfma", False), ("1", "preshuffle", False)],
)
def test_fp4_stage_takes_the_switch_and_the_mfma_layout(
    monkeypatch, flag, layout, want
):
    """The builder's gate (`fp4_stage.enabled`), on the CPU job too: the
    compile-only test of it runs only where the GPU workflow does."""
    from aiter_stub import atom_under_stubs

    with atom_under_stubs() as load:
        fp4_stage = load("atom.model_ops.indexer.fp4_stage")
    monkeypatch.setenv("ATOM_DCP_FP4_INDEX_STAGE_FUSED", flag)
    assert fp4_stage.enabled(layout) is want


@pytest.mark.parametrize(
    "fp4, dcp, flag, layout, staged",
    [
        (True, 8, "1", "mfma", True),
        (True, 8, "0", "mfma", False),
        (True, 8, "1", "preshuffle", False),
        (True, 1, "1", "mfma", False),
        (False, 8, "1", "mfma", False),
    ],
)
def test_the_builder_stages_a_dcp_fp4_prefill_only_where_the_gate_says(
    monkeypatch, fp4, dcp, flag, layout, staged
):
    """`AiterMLAMetadataBuilder._init_dcp_fp4_staging`: an FP4 index cache
    under DCP builds the row-swizzle table, and stages through `fp4_stage` (its
    kernels warmed) only with the switch on and the MFMA layout."""
    from aiter_stub import atom_under_stubs

    with atom_under_stubs() as load:
        aiter_mla = load("atom.model_ops.attentions.aiter_mla")
        fp4_stage = load("atom.model_ops.indexer.fp4_stage")
    warmed = []
    monkeypatch.setattr(aiter_mla, "fp4_stage", fp4_stage)
    monkeypatch.setattr(fp4_stage, "warmup", warmed.append)
    monkeypatch.setattr(aiter_mla, "decompose_slots_triton", lambda *a: None)
    monkeypatch.setenv("ATOM_DCP_FP4_INDEX_STAGE_FUSED", flag)
    builder = SimpleNamespace(_indexer_fp4=fp4, dcp_world_size=dcp, device="cpu")
    runner = SimpleNamespace(
        block_size=64, config=SimpleNamespace(index_cache_layout=layout)
    )
    aiter_mla.AiterMLAMetadataBuilder._init_dcp_fp4_staging(builder, runner)
    assert (builder._fp4_scale_row_lut is not None) is (fp4 and dcp > 1)
    assert builder._fp4_stage_rows is staged
    assert warmed == (["cpu"] if staged else [])
