# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import ast
import re
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import require_gpu_stack

from atom.models.glm52.mono.config import native_config as glm52_native_config
from atom.models.glm52.mono.kernels import layout as glm_layout
from atom.models.glm52.mono.kernels.geometry_config import (
    EPS,
    GLM5_AGENTX_BATCHES,
    GLM5_CONFIG,
    GLM5_GRAPH_BATCHES,
    AttentionWeight,
    glm5_kernel_samples,
    glm5_tp_config,
)


def _mono_module(name):
    import importlib
    from unittest.mock import MagicMock

    from tests.aiter_stub import stubbed_aiter

    with stubbed_aiter():
        parallel_state = sys.modules["aiter.dist.parallel_state"]
        for attr in (
            "get_tensor_model_parallel_rank",
            "get_tensor_model_parallel_world_size",
            "get_tp_group",
        ):
            parallel_state.__dict__.setdefault(attr, MagicMock())
        return importlib.import_module(name)


def _glm_mono_module():
    # `mono.dispatch` reaches `mono.runner`, which imports `model_ops.
    # attention_mla` and so Triton. `stubbed_aiter` covers AITER but not
    # Triton, whose kernels in attention_mla probe the GPU arch at import, so
    # this skips on the CPU-only gate and on a host without a GPU, and runs
    # wherever the GPU toolchain and a GPU are present.
    require_gpu_stack("triton", reason="mono.runner imports attention_mla")
    return _mono_module("atom.models.glm52.mono.dispatch")


def _glm_mono_config_module():
    return _mono_module("atom.models.glm52.mono.config")


def _glm_mono_contract_module():
    return _mono_module("atom.models.glm52.mono.contract")


def _glm_mono_weights_module():
    return _mono_module("atom.models.glm52.mono.weights")


def _glm_mono_runner_module():
    require_gpu_stack("triton", reason="mono.runner imports attention_mla")
    return _mono_module("atom.models.glm52.mono.runner")


def _preshuffle_linear_weight(weight):
    import torch

    raw = weight.view(torch.uint8)
    *lead, rows, packed_cols = raw.shape
    lane_k = 16 // raw.element_size()
    tiled = raw.reshape(
        *lead,
        rows // 16,
        16,
        packed_cols // 32,
        32 // lane_k,
        lane_k,
    )
    nlead = len(lead)
    order = list(range(nlead)) + [nlead, nlead + 2, nlead + 3, nlead + 1, nlead + 4]
    return tiled.permute(*order).contiguous().reshape_as(raw).view(weight.dtype)


def _preshuffled_mxfp4_linear(source):
    import torch

    from atom.mono.weights.formats import (
        dequantize_mxfp4,
        quantize_mxfp4,
    )

    packed, scale = quantize_mxfp4(source)
    rows = source.shape[0]
    fp4_dtype = torch.float4_e2m1fn_x2
    shuffled_weight = _preshuffle_linear_weight(packed).view(fp4_dtype)
    shuffled_weight.is_shuffled = True
    groups = scale.shape[1]
    shuffled_scale = (
        scale.reshape(rows // 32, 2, 16, groups // 8, 2, 4)
        .permute(0, 3, 5, 2, 4, 1)
        .contiguous()
        .reshape(rows, groups)
    )
    linear = SimpleNamespace(
        input_size=source.shape[1],
        output_size=source.shape[0],
        quant_type=SimpleNamespace(name="per_1x32"),
        params_dtype=fp4_dtype,
        weight=shuffled_weight,
        weight_scale=shuffled_scale,
    )
    expected = dequantize_mxfp4(packed, scale).to(torch.bfloat16)
    return linear, expected


def _preshuffled_per_token_fp8_linear(source):
    import torch

    fp8_dtype = torch.float8_e4m3fn
    scale = source.abs().amax(dim=1, keepdim=True).float() / 448.0
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    native = (source.float() / scale).clamp(-448, 448).to(fp8_dtype)
    shuffled = _preshuffle_linear_weight(native)
    shuffled.is_shuffled = True
    linear = SimpleNamespace(
        input_size=source.shape[1],
        output_size=source.shape[0],
        quant_type=SimpleNamespace(name="per_Token"),
        params_dtype=fp8_dtype,
        weight=shuffled,
        weight_scale=scale,
        is_output_padded=False,
    )
    return linear, (native.float() * scale).to(torch.bfloat16)


def _kimi_c1_context():
    import torch

    metadata = SimpleNamespace(
        num_prefills=0,
        num_decodes=0,
        num_spec_decodes=1,
        num_actual_tokens=8,
        replayssm=False,
        spec_state_indices_tensor=torch.arange(8, dtype=torch.int32).view(1, 8),
        num_accepted_tokens=torch.ones(1, dtype=torch.int32),
    )
    return SimpleNamespace(
        context=SimpleNamespace(is_prefill=False),
        ubatch_slices=None,
        attn_metadata=SimpleNamespace(kda_metadata=metadata),
        kv_cache_data={},
    )


def test_public_package_import_is_lazy():
    """Importing the kernels package must not pull the kernel in with it.

    ``kernels/__init__`` names ``Glm5MonoKernel`` in ``__all__`` and loads it
    from ``__getattr__``; importing the package has to stay cheap, because
    anything that merely checks the name would otherwise pay a FlyDSL trace.
    """
    code = """
import sys
import atom.models.glm52.mono.kernels
assert 'atom.models.glm52.mono.kernels.kernel' not in sys.modules
assert 'atom.models.glm52.mono.kernels.op' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_peer_buffer_allocation_failure_is_collective(monkeypatch):
    import torch

    from atom.mono.runtime import peer_memory as runtime
    from atom.mono.runtime.consensus import MonoUnsupported

    gathers = []
    monkeypatch.setattr(runtime.torch.cuda, "current_device", lambda: 0)

    def fail_allocation(*_args, **_kwargs):
        raise RuntimeError("rank 0 allocation failed")

    def all_gather_object(output, local, *, group):
        gathers.append((local, group))
        output[:] = [local, (None, (b"peer-handle", 0))]

    monkeypatch.setattr(runtime, "uncached_bytes", fail_allocation)
    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)
    monkeypatch.setattr(
        torch.distributed,
        "barrier",
        lambda **_kwargs: pytest.fail("failed readiness must skip the final barrier"),
    )

    group = object()
    with pytest.raises(
        MonoUnsupported, match="allocation/export failed.*rank 0 allocation failed"
    ):
        runtime.SymmetricPeerBuffer(256, rank=0, npes=2, group=group)

    assert len(gathers) == 1
    assert gathers[0][1] is group


def test_peer_buffer_remote_open_failure_is_collective(monkeypatch):
    import torch

    from atom.mono.runtime import peer_memory as runtime
    from atom.mono.runtime.consensus import MonoUnsupported

    class Storage:
        device = torch.device("cuda", 0)

        @staticmethod
        def data_ptr():
            return 0x1000

    gathers = []
    closed = []
    open_calls = []
    monkeypatch.setattr(runtime.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(runtime, "uncached_bytes", lambda *_args: Storage())
    monkeypatch.setattr(runtime, "get_allocation_base", lambda _address: 0x1000)
    monkeypatch.setattr(runtime, "get_ipc_handle", lambda _base: b"local-handle")

    def open_ipc_handle(handle):
        open_calls.append(handle)
        if len(open_calls) == 2:
            raise RuntimeError("rank 0 open failed")
        return 0x2000

    monkeypatch.setattr(runtime, "open_ipc_handle", open_ipc_handle)
    monkeypatch.setattr(runtime, "close_ipc_handle", closed.append)

    def all_gather_object(output, local, *, group):
        gathers.append((local, group))
        if len(gathers) == 1:
            output[:] = [
                local,
                (None, (b"peer-1-handle", 16)),
                (None, (b"peer-2-handle", 32)),
            ]
        else:
            output[:] = [local, None, None]

    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)
    monkeypatch.setattr(
        torch.distributed,
        "barrier",
        lambda **_kwargs: pytest.fail("failed open must skip the final barrier"),
    )
    monkeypatch.setattr(
        runtime.torch,
        "tensor",
        lambda *_args, **_kwargs: pytest.fail(
            "failed open must skip address publication"
        ),
    )

    group = object()
    with pytest.raises(MonoUnsupported, match="open failed.*rank 0 open failed"):
        runtime.SymmetricPeerBuffer(256, rank=0, npes=3, group=group)

    assert len(gathers) == 2
    assert all(call_group is group for _, call_group in gathers)
    assert closed == [0x2000]


def test_tp_validation_consensus_propagates_peer_failure(monkeypatch):
    import torch

    from atom.mono.runtime.consensus import (
        MonoUnsupported,
        tp_uniform_local_validation,
    )

    expected_group = object()

    def all_gather_object(output, local, *, group):
        assert local is None
        assert group is expected_group
        output[:] = [None, "ValueError: rank-local layout"]

    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)
    with pytest.raises(MonoUnsupported, match="rank 1: ValueError: rank-local layout"):
        tp_uniform_local_validation(
            None,
            group=expected_group,
            world_size=2,
            context="weight mapping failed",
        )


def test_glm_int64_metadata_uses_low_int32_words_for_all_rows():
    import torch

    values = torch.tensor([7, 129, -1, 2**31 - 1], dtype=torch.int64)
    words = values.view(torch.int32)

    assert values.dtype is torch.int64
    assert torch.equal(words[::2], values.to(torch.int32))
    assert words[1].item() == 0
    assert words[2].item() == 129


def test_glm_kernel_indexes_int64_metadata_as_word_offsets():
    kernel = (
        Path(__file__).parents[1]
        / "atom"
        / "models"
        / "glm52"
        / "mono"
        / "kernels"
        / "kernel.py"
    )
    tree = ast.parse(kernel.read_text())
    helpers = {
        name: next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == name
        )
        for name in ("row_position", "row_slot", "row_index_bounds")
    }
    for name, helper in helpers.items():
        forbidden = [
            node
            for node in ast.walk(helper)
            if isinstance(node, ast.Call)
            and (
                (isinstance(node.func, ast.Name) and node.func.id == "_uniform")
                or (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "readfirstlane"
                )
            )
        ]
        assert not forbidden, f"{name} must preserve lane-varying sample indices"

    for helper_name, pointer_name in (
        ("row_position", "positions"),
        ("row_slot", "slot_mapping"),
    ):
        helper = helpers[helper_name]
        load = next(
            node
            for node in ast.walk(helper)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "buffer_load"
        )
        resource = load.args[0]
        assert isinstance(resource, ast.Call)
        assert isinstance(resource.args[0], ast.Name)
        assert resource.args[0].id == pointer_name
        offset = load.args[1]
        assert isinstance(offset, ast.BinOp) and isinstance(offset.op, ast.Mult)
        assert isinstance(offset.left, ast.Name) and offset.left.id == "s"
        assert isinstance(offset.right, ast.Constant) and offset.right.value == 2
        dtype = next(
            keyword.value for keyword in load.keywords if keyword.arg == "dtype"
        )
        assert isinstance(dtype, ast.Attribute)
        assert isinstance(dtype.value, ast.Name) and dtype.value.id == "T"
        assert dtype.attr == "i32"


def test_glm_native_fp4_agentx_concurrency_contract():
    assert GLM5_AGENTX_BATCHES == (1, 2)


@pytest.mark.parametrize(
    "override",
    [
        {"samples": 4},
        {"tp_size": 2},
        {"kv_cache_dtype": "auto"},
        {"kv_cache_dtype": "bf16"},
        {"mtp": False},
        {"query_length": 1},
        {"query_length": 4},
        {"query_length": 6},
    ],
)
def test_unsupported_glm_forward_falls_back(override):
    args = {
        "samples": 5,
        "tp_size": 4,
        "kv_cache_dtype": "fp8",
        "mtp": True,
        "query_length": 5,
    }
    args.update(override)
    assert glm52_native_config(**args) is None


def test_glm_announces_samples_once_on_rank_zero(monkeypatch):
    import torch

    module = _glm_mono_runner_module()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    rank = [0]
    messages = []
    layers = [SimpleNamespace(layer_idx=layer_idx) for layer_idx in (1, 2)]

    class FakeOwned:
        op = SimpleNamespace(launch="glm5_mono_s5_tp4")

        def close(self):
            pass

    op_module = types.ModuleType("atom.models.glm52.mono.kernels.op")
    op_module.prepare_glm5_weights = lambda *_args: {}
    monkeypatch.setitem(sys.modules, op_module.__name__, op_module)
    monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: rank[0])
    monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(
        module, "get_tp_group", lambda: SimpleNamespace(cpu_group=object())
    )
    monkeypatch.setattr(module, "bf16_vector", lambda tensor, *_args: tensor)
    monkeypatch.setattr(module, "layer_weights", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(module, "_GlmLayerOp", lambda *_args, **_kwargs: FakeOwned())
    # `_build` reads the indexer-q quant decision from each layer before it
    # makes the op; these layers carry only `layer_idx`, so that decision is
    # stubbed rather than derived from attention fields they do not have.
    monkeypatch.setattr(module, "_refresh_quantizes_q", lambda _layer: False)
    monkeypatch.setattr(
        module, "tp_uniform_local_validation", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(module.logger, "info", lambda *args: messages.append(args))
    # a compiled launcher's kernel names: here the fake launcher is its name
    monkeypatch.setattr(module, "kernel_names", lambda launch: [launch])

    def runner():
        value = object.__new__(module.Glm52MonoRunner)
        value._lm = SimpleNamespace(
            model=SimpleNamespace(norm=SimpleNamespace(weight=object()))
        )
        value._atom_config = SimpleNamespace(
            hf_config=SimpleNamespace(index_topk=2048),
            tensor_parallel_size=4,
            kv_cache_dtype="fp8",
            speculative_config=SimpleNamespace(method="mtp"),
        )
        value._shard = glm5_tp_config(4)
        value._query_length = 5
        # This runner bypasses `__init__`, so every container that `prepare`
        # or `close` touches has to be created here -- including the fused
        # ones, which both methods touch unconditionally even with the fused
        # indexer off (`prepare` counts the fused layers of the width it is
        # announcing, `close` clears all of them).
        for attribute in (
            "_ops",
            "_weights",
            "_prepared",
            "_runtimes",
            "_fused_ops",
            "_fused_weights",
            "_fused_prepared",
            "_fused_runtimes",
            # the per-chunk launch counts the one-epoch-per-step scheme needs:
            # each runtime numbers its own launches 0 .. N-1, so `prepare`
            # records 18 (full) and 57 (shared) rather than 75 and 75
            "_base_launches",
            "_fused_launches",
        ):
            setattr(value, attribute, {})
        value._refused, value._announced = set(), set()
        value._attention = module.AttentionWeight.FP8_PTPC
        value._cur_pos = None
        value._fused_indexer_on = False
        value._indexer_cp = False
        value.layers = lambda: layers
        return value

    rank_zero = runner()
    assert rank_zero.prepare(5)
    assert rank_zero.prepare(5)
    assert rank_zero.prepare(10)
    # a width's first forward announces it, once: its kernels by name (a name
    # carries the build, the fused indexer included), so an arm is verifiable
    # from its log alone
    assert messages == []
    for chunk in (5, 5, 10):
        rank_zero._announce(chunk)
    rank[0] = 1
    other = runner()
    assert other.prepare(5)
    other._announce(5)
    assert messages == [
        ("GLM-5.2 MonoKernel on: %s", "glm5_mono_s5_tp4"),
        ("GLM-5.2 MonoKernel on: %s", "glm5_mono_s5_tp4"),
    ]
    rank_zero.close()
    assert rank_zero._announced == set()


def test_glm_scaled_fp4_dispatch_contract():
    config = glm52_native_config(
        samples=5,
        tp_size=4,
        kv_cache_dtype="fp8",
        mtp=True,
        query_length=5,
    )
    assert config == glm5_tp_config(4)


def test_glm_tp8_dispatches_the_reference_shard():
    # TP8 is the kernel's reference shard (8 heads / 256 intermediate per rank).
    config = glm52_native_config(
        samples=4,
        tp_size=8,
        kv_cache_dtype="fp8",
        mtp=True,
        query_length=4,
    )
    assert config == glm5_tp_config(8) == GLM5_CONFIG


def test_glm_tp4_geometry_and_padded_graph_ladder():
    tp8, tp4 = glm5_tp_config(8), glm5_tp_config(4)
    assert (tp8.local_heads, tp8.inter) == (8, 256)
    assert (tp4.local_heads, tp4.inter) == (16, 512)
    assert tp8.local_heads * 8 == tp4.local_heads * 4
    assert tp8.inter * 8 == tp4.inter * 4
    assert tp4.n_experts + tp4.num_shared_experts == 257
    for batch in GLM5_GRAPH_BATCHES:
        samples = batch * 5
        assert (
            glm52_native_config(
                samples=samples,
                tp_size=4,
                kv_cache_dtype="fp8",
                mtp=True,
                query_length=5,
            )
            == tp4
        )
        chunk = glm5_kernel_samples(samples, 5)
        assert chunk in (5, 10) and chunk % 5 == 0 and samples % chunk == 0


def test_glm_q6_sparse_rows_are_intra_request_causal():
    slots = [100 + i for i in range(12)]
    flat, indptr, expected = [], [0], []
    for request in range(2):
        request_slots = slots[request * 6 : (request + 1) * 6]
        for token in range(6):
            row = [10 + request] + request_slots[: token + 1]
            expected.append(row)
            flat.extend(row)
            indptr.append(len(flat))
    for sample, row in enumerate(expected):
        actual = glm_layout.sparse_cache_rows(
            flat, sample=sample, topk=2048, sparse_kv_indptr=indptr
        )
        assert actual == row
        request, token = divmod(sample, 6)
        assert set(actual).isdisjoint(
            slots[request * 6 + token + 1 : (request + 1) * 6]
        )


def test_glm_tp4_symmetric_and_split_schedule_contracts():
    cfg, samples = glm5_tp_config(4), 12
    assert glm_layout.uv_by_head(4, 1)
    assert not glm_layout.uv_by_head(3, 1)
    assert not glm_layout.uv_by_head(4, 4)
    scratch, symmetric = glm_layout.layout(
        samples, cfg.local_heads, 4, 2048, inter=cfg.inter
    )
    part = 4 * samples * cfg.hidden * 8
    assert scratch["mid"] >= 0
    assert symmetric["_part_stride"] == part and symmetric["_bytes"] == 4 * part
    stages = dict(
        glm_layout.stage_tasks(
            samples,
            cfg.local_heads,
            2048,
            expert_mxfp4=True,
            inter=cfg.inter,
            uv_by_head=glm_layout.uv_by_head(samples, 1),
        )
    )
    assert stages["split"] == samples * 2 * (
        2048 // glm_layout.sparse_keys_per_task(samples, cfg.local_heads)
    )
    assert stages["uv"] == samples * cfg.local_heads * 2
    assert stages["ug"] >= samples * 9 * (cfg.inter // glm_layout.UG_TILE)
    assert [glm_layout.down_prefetch_batch(s, True) for s in (4, 5, 6, 8, 12)] == [
        9,
        4,
        4,
        3,
        3,
    ]


def test_glm_chunk12_covers_routing_expert_tiles_and_down_lds():
    assert glm_layout.sample_wave_batches(12) == 2
    assert glm_layout.ug_task_rounds(256) == 1
    assert glm_layout.ug_task_rounds(512) == 2
    routed = [
        wave + batch * glm_layout.WAVES
        for batch in range(glm_layout.sample_wave_batches(12))
        for wave in range(glm_layout.WAVES)
        if wave + batch * glm_layout.WAVES < 12
    ]
    expert_tiles = [
        cta + task_round * glm_layout.BLOCKS
        for task_round in range(glm_layout.ug_task_rounds(512))
        for cta in range(glm_layout.BLOCKS)
    ]
    assert routed == list(range(12))
    assert expert_tiles == list(range(512))
    assert [
        glm_layout.split_acc_head(group, lane_group, element)
        for group in range(2)
        for lane_group in range(2)
        for element in range(4)
    ] == list(range(16))
    assert [glm_layout.split_score_column(wave, 0) for wave in range(8)] == list(
        range(8)
    )
    assert [glm_layout.fp8_kv_upper_pair_lane(lane) for lane in range(0, 16, 4)] == [
        2,
        6,
        10,
        14,
    ]
    assert [
        glm_layout.fp8_pe_upper_pair_lane(lane) for lane in range(0, 16, 2)
    ] == list(range(1, 16, 2))
    assert glm_layout.down_x_words(12, 512, True) == 27_648


def test_glm_layout_covers_only_requested_decode_batches():
    for samples in (4, 8):
        scratch, symmetric = glm_layout.layout(samples, 8, 8, 2048)
        assert scratch["_bytes"] > 0
        assert symmetric["_bytes"] > 0


def test_glm_flat_and_paged_sparse_indices_are_physical_rows():
    indices = [90, 91, 92, 93, 40, 41, 42, 43]
    assert list(
        glm_layout.sparse_cache_rows(
            indices,
            sample=0,
            topk=4,
            cur_pos=1,
        )
    ) == [0, 1]
    assert list(
        glm_layout.sparse_cache_rows(
            indices,
            sample=1,
            topk=4,
            cur_pos=8,
        )
    ) == [40, 41, 42, 43]

    physical = [17, 3, 99, 8, 70]
    indptr = [0, 2, 5]
    assert glm_layout.sparse_cache_rows(
        physical,
        sample=0,
        topk=4,
        sparse_kv_indptr=indptr,
    ) == [17, 3]
    assert glm_layout.sparse_cache_rows(
        physical,
        sample=1,
        topk=4,
        sparse_kv_indptr=indptr,
    ) == [99, 8, 70]


def test_glm_padded_rows_use_safe_physical_row_without_cache_store():
    physical = [17]
    indptr = [0, 1, 1, 1, 1]

    active = glm_layout.paged_row_contract(physical, indptr, 0)
    assert active == {
        "active": True,
        "context": 1,
        "index_base": 0,
        "safe_row": 17,
        "write_cache": True,
    }
    for sample in range(1, 4):
        padded = glm_layout.paged_row_contract(physical, indptr, sample)
        assert padded == {
            "active": False,
            "context": 0,
            "index_base": 0,
            "safe_row": 0,
            "write_cache": False,
        }
        assert (
            glm_layout.sparse_cache_rows(
                physical,
                sample=sample,
                topk=4,
                sparse_kv_indptr=indptr,
            )
            == []
        )


def test_glm_full_and_shared_layers_use_one_sparse_buffer():
    import torch

    module = _glm_mono_contract_module()
    shared = torch.arange(16, dtype=torch.int32)
    full_indexer = SimpleNamespace(sparse_kv_indices_buffer=shared)
    full = SimpleNamespace(
        self_attn=SimpleNamespace(
            mla_attn=SimpleNamespace(
                impl=SimpleNamespace(sparse_kv_indices_buffer=shared)
            ),
            indexer=full_indexer,
        )
    )
    reused = SimpleNamespace(
        self_attn=SimpleNamespace(
            mla_attn=SimpleNamespace(
                impl=SimpleNamespace(sparse_kv_indices_buffer=shared)
            ),
            indexer=None,
        )
    )

    assert module.shared_sparse_buffer([full, reused]).data_ptr() == shared.data_ptr()
    reused.self_attn.mla_attn.impl.sparse_kv_indices_buffer = shared.clone()
    with pytest.raises(module.MonoUnsupported, match="do not share"):
        module.shared_sparse_buffer([full, reused])


def test_glm_kv_caches_ok_refuses_unallocated_caches():
    """The startup memory-profile forward runs before the KV caches are
    allocated (``kv_cache_data`` is None): mono refuses that step instead of
    indexing None, and accepts the same step once a fused cache is there."""
    import torch

    module = _glm_mono_contract_module()
    layers = [SimpleNamespace(layer_idx=3)]
    shared = torch.zeros(16, dtype=torch.int32)

    def caches_ok(kv_cache_data):
        return module.kv_caches_ok(
            SimpleNamespace(kv_cache_data=kv_cache_data),
            layers,
            "bf16",
            GLM5_CONFIG,
            shared,
            8,
        )

    assert caches_ok(None) is False
    cache = torch.zeros(
        4, 1, GLM5_CONFIG.kv_lora + GLM5_CONFIG.pe_dim, dtype=torch.bfloat16
    )
    assert caches_ok({"layer_3": SimpleNamespace(k_cache=cache)}) is True


def test_glm_refresh_indexer_quantizes_q_where_the_attention_does():
    """``_refresh_quantizes_q`` reads the decisions the model made at init
    (``Indexer.quantized_q`` in FP8, the input norm's column-major 128-group
    FP8 quant, not the attention's Triton branch), and the FP8 refresh hands
    fused_qkv_a_proj the input norm's FP8 output with its scale and the
    indexer the q_a norm's FP8 q with its scale (and a folded projection's
    k / weights)."""
    import torch

    from tests.aiter_stub import atom_without_aiter

    with atom_without_aiter() as load, pytest.MonkeyPatch.context() as mp:
        runner = load("atom.models.glm52.mono.runner")
        fp8 = runner.dtypes.fp8
        mp.setattr(runner, "use_triton_gemm", lambda: False)

        def layer(
            quantized_q=True,
            quant_dtype=fp8,
            transpose_scale=True,
            e8m0=False,
            indexer=True,
            skip_topk=False,
        ):
            return SimpleNamespace(
                self_attn=SimpleNamespace(
                    indexer=(
                        SimpleNamespace(quantized_q=quantized_q) if indexer else None
                    ),
                    skip_topk=skip_topk,
                    quant_dtype=quant_dtype,
                ),
                input_layernorm=SimpleNamespace(
                    _aiter_transpose_scale=transpose_scale, _aiter_e8m0_scale=e8m0
                ),
            )

        assert runner._refresh_quantizes_q(layer())
        for off in (
            {"indexer": False},
            {"skip_topk": True},
            {"quantized_q": False},
            {"quant_dtype": torch.bfloat16},
            {"transpose_scale": False},
            {"e8m0": True},
        ):
            assert not runner._refresh_quantizes_q(layer(**off)), off
        mp.setattr(runner, "use_triton_gemm", lambda: True)
        assert not runner._refresh_quantizes_q(layer())

        # The FP8 refresh's wiring, its kernels replaced.
        seen = {}
        x_fp8, x_scale = torch.zeros(2, 8), torch.ones(2, 1)
        normalized = torch.full((2, 8), 2.0)
        qr, qr_scale = torch.zeros(2, 4), torch.full((2, 1), 3.0)

        def norm_quant(state, residual, weight, eps, **kwargs):
            seen["norm"] = kwargs
            return x_fp8, x_scale, normalized

        def q_norm_quant(q_c, weight, eps, **kwargs):
            seen["q_c"] = q_c
            return (qr, qr_scale), None, None, None

        layernorm = types.ModuleType("atom.model_ops.layernorm")
        layernorm.rms_norm_per_group_fp8_quant = norm_quant
        deepseek_v2 = types.ModuleType("atom.models.deepseek_v2")
        deepseek_v2._fuse_rmsnorm_quant = q_norm_quant
        mp.setitem(sys.modules, "atom.model_ops.layernorm", layernorm)
        mp.setitem(sys.modules, "atom.models.deepseek_v2", deepseek_v2)

        class Indexer:
            quantized_q = True

            def __call__(self, *args, **kwargs):
                seen["indexer"] = (args, kwargs)

        state, positions, rope = torch.ones(2, 8), torch.arange(2), object()
        for split in ([4, 2, 1], [4, 2, 1, 3, 1]):
            qkv = torch.arange(2 * sum(split), dtype=torch.float32).view(2, -1)

            def qkv_a(x, scale, qkv=qkv):
                seen["qkv_a"] = (x, scale)
                return qkv

            refreshed = SimpleNamespace(
                self_attn=SimpleNamespace(
                    indexer=Indexer(),
                    skip_topk=False,
                    fused_qkv_a_proj=qkv_a,
                    qkv_a_split=split,
                    q_a_layernorm=SimpleNamespace(weight=torch.ones(4), eps=1e-6),
                    quant_dtype=fp8,
                    qknorm_quant_type=None,
                    indexer_rope_emb=rope,
                ),
                input_layernorm=SimpleNamespace(weight=torch.ones(8), eps=1e-6),
            )
            seen.clear()
            runner.Glm52MonoRunner._refresh_indexer(refreshed, state, positions, True)
            assert seen["norm"]["transpose_scale"] is True
            assert seen["qkv_a"][0] is x_fp8 and seen["qkv_a"][1] is x_scale
            assert torch.equal(seen["q_c"], qkv[:, :4])
            args, kwargs = seen["indexer"]
            assert args[0] is normalized
            assert args[1] is qr
            assert args[2] is qr_scale
            assert args[3] is positions and args[4] is rope
            folded = kwargs["projected_k_weights"]
            if len(split) == 3:
                assert folded is None
            else:
                assert [part.tolist() for part in folded] == [
                    qkv[:, 7:10].tolist(),
                    qkv[:, 10:].tolist(),
                ]


def test_glm_bf16_linear_mapping():
    import torch

    module = _glm_mono_weights_module()
    from atom.mono.weights.layer import linear_bf16

    weight = torch.arange(2 * 5 * 3, dtype=torch.float32).to(torch.bfloat16).view(10, 3)
    linear = SimpleNamespace(
        input_size=3,
        output_size=10,
        weight=weight,
        quant_type=SimpleNamespace(name="No"),
        params_dtype=torch.bfloat16,
    )
    assert (
        linear_bf16(
            linear,
            name="kv_b_proj",
            logical_rows=10,
            logical_cols=3,
        ).data_ptr()
        == weight.data_ptr()
    )

    linear.weight = weight.float()
    with pytest.raises(
        module.MonoUnsupported,
        match=r"kv_b_proj BF16 weight has dtype torch\.float32",
    ):
        linear_bf16(
            linear,
            name="kv_b_proj",
            logical_rows=10,
            logical_cols=3,
        )


@pytest.mark.skipif(
    not hasattr(__import__("torch"), "float8_e4m3fn"),
    reason="E4M3 FP8 dtype is unavailable",
)
def test_glm_recipe_per_token_fp8_attention_mapping():
    import torch

    module = _glm_mono_weights_module()
    from atom.mono.weights.layer import linear_ptpc_fp8
    from atom.mono.weights.packing import pack_ptpc_fp8

    source = torch.randn(16, 64, dtype=torch.bfloat16)
    linear, _ = _preshuffled_per_token_fp8_linear(source)
    weight, scale = linear_ptpc_fp8(
        linear,
        name="q_b_proj",
        logical_rows=16,
        logical_cols=64,
    )

    assert weight.data_ptr() == linear.weight.data_ptr()
    assert scale.data_ptr() == linear.weight_scale.data_ptr()
    native = torch.randn(16, 64).to(torch.float8_e4m3fn)
    assert torch.equal(
        pack_ptpc_fp8(native).view(native.dtype).view_as(native),
        _preshuffle_linear_weight(native),
    )

    batched = torch.randn(2, 6, 64).to(torch.float8_e4m3fn)
    batched_scale = torch.ones(1, dtype=torch.float32)
    flat, head_scale = module._batched_fp8(
        batched,
        batched_scale,
        name="W_V",
        shape=(2, 6, 64),
    )
    assert flat.shape == (12, 64)
    assert flat.data_ptr() == batched.data_ptr()
    assert head_scale.data_ptr() == batched_scale.data_ptr()


def _block128_fp8_linear(stored_rows, cols):
    """A preshuffled 128x128 block-FP8 linear as production stores it, with its
    row-major codes and its ``[ceil(rows / 128), cols / 128]`` block scales."""
    import torch

    codes = torch.randn(stored_rows, cols).to(torch.float8_e4m3fn)
    scale = torch.rand((stored_rows + 127) // 128, cols // 128) + 0.5
    weight = torch.nn.Parameter(_preshuffle_linear_weight(codes), requires_grad=False)
    weight.is_shuffled = True
    linear = SimpleNamespace(
        weight=weight,
        weight_scale=scale,
        quant_type=SimpleNamespace(name="per_1x128"),
        params_dtype=torch.float8_e4m3fn,
        is_output_padded=False,
    )
    return linear, codes, scale


@pytest.mark.skipif(
    not hasattr(__import__("torch"), "float8_e4m3fn"),
    reason="E4M3 FP8 dtype is unavailable",
)
@pytest.mark.parametrize(
    "logical_rows",
    [
        # a merged projection whose last scale block is partial: all three
        # stored scale rows are read
        264,
        # the logical rows end on a block boundary: the stored rows cross into
        # a third scale block, which is cut
        256,
    ],
)
def test_glm_block128_fp8_attention_mapping(logical_rows):
    import torch

    from atom.mono.weights.layer import linear_block128_fp8

    # 272 stored rows, 256 columns: two 128-column scale blocks
    linear, codes, scale = _block128_fp8_linear(272, 256)
    rows, row_scale = linear_block128_fp8(
        linear,
        name="fused_qkv_a_proj",
        logical_rows=logical_rows,
        logical_cols=256,
    )

    # the checkpoint's own codes and scales, row-major, cut to the logical rows
    assert torch.equal(rows.view(torch.uint8), codes[:logical_rows].view(torch.uint8))
    assert torch.equal(row_scale, scale[: (logical_rows + 127) // 128])
    # dequantized the way the kernel's unit_fp8x2 indexes the scale:
    # scale row = weight row // 128, scale column = k // 128
    r = torch.arange(logical_rows).view(-1, 1)
    k = torch.arange(256).view(1, -1)
    kernel_scale = row_scale.view(-1)[(r // 128) * 2 + k // 128]
    block_scale = scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
    expected = codes[:logical_rows].float() * block_scale[:logical_rows]
    assert torch.equal(rows.float() * kernel_scale, expected)


@pytest.mark.skipif(
    not hasattr(__import__("torch"), "float8_e4m3fn"),
    reason="E4M3 FP8 dtype is unavailable",
)
@pytest.mark.parametrize(
    "case, match",
    [
        ("quant_type", "must use 128x128 block FP8"),
        ("params_dtype", "must use E4M3 FP8 weights"),
        ("rows_beyond_storage", "weight shape"),
        ("cols", "weight shape"),
        ("padding", "output padding does not preserve 264 logical rows"),
        ("cols_off_scale_blocks", "does not tile into 128-column scale blocks"),
        ("scale_rows", "block scale"),
        ("scale_dtype", "block scale"),
        ("scale_missing", "block scale"),
        ("preshuffle_alignment", r"preshuffled FP8 shape must align to \(16, 32\)"),
    ],
)
def test_glm_block128_fp8_attention_refusals(case, match):
    import torch

    module = _glm_mono_weights_module()
    from atom.mono.weights.layer import linear_block128_fp8

    linear, _, scale = _block128_fp8_linear(272, 256)
    logical_rows, logical_cols = 264, 256
    if case == "quant_type":
        linear.quant_type = SimpleNamespace(name="per_Token")
    elif case == "params_dtype":
        linear.params_dtype = torch.bfloat16
    elif case == "rows_beyond_storage":
        logical_rows = 288
    elif case == "cols":
        logical_cols = 128
    elif case == "padding":
        linear.is_output_padded = True
        linear._output_size_before_padding = 272
    elif case == "cols_off_scale_blocks":
        # 192 columns: preshuffle-aligned, but not whole 128-column blocks
        linear, _, _ = _block128_fp8_linear(272, 192)
        logical_cols = 192
    elif case == "scale_rows":
        linear.weight_scale = scale[:2]
    elif case == "scale_dtype":
        linear.weight_scale = scale.to(torch.bfloat16)
    elif case == "scale_missing":
        linear.weight_scale = None
    else:
        # 264 stored rows are not whole 16-row preshuffle tiles
        weight = torch.nn.Parameter(
            torch.zeros(264, 256).to(torch.float8_e4m3fn), requires_grad=False
        )
        weight.is_shuffled = True
        linear.weight = weight
    with pytest.raises(module.MonoUnsupported, match=match):
        linear_block128_fp8(
            linear,
            name="fused_qkv_a_proj",
            logical_rows=logical_rows,
            logical_cols=logical_cols,
        )


def test_glm_default_page_size_accepted_and_segmented_refused(monkeypatch):
    module = _glm_mono_module()
    # ``config_refusal`` is where ``is_plugin_mode`` and these two env vars are
    # read, so that is the module the patches must land on; patching them on
    # ``dispatch`` would leave the refusal under test unexercised.
    config = _glm_mono_config_module()
    cfg = GLM5_CONFIG
    hf_config = SimpleNamespace(
        model_type="glm_moe_dsa",
        hidden_size=cfg.hidden,
        num_attention_heads=cfg.local_heads * 8,
        q_lora_rank=cfg.q_lora,
        kv_lora_rank=cfg.kv_lora,
        qk_rope_head_dim=cfg.pe_dim,
        qk_nope_head_dim=cfg.nope_dim,
        v_head_dim=cfg.v_dim,
        n_routed_experts=cfg.n_experts,
        num_experts_per_tok=cfg.top_k,
        n_shared_experts=cfg.num_shared_experts,
        index_topk=2048,
        routed_scaling_factor=cfg.route_scale,
        scoring_func="sigmoid",
        topk_method="noaux_tc",
        norm_topk_prob=True,
        rms_norm_eps=EPS,
        moe_intermediate_size=cfg.inter * 8,
        # as `amd/GLM-5.2-MXFP4` sets it: the flag's default is NeoX, which
        # the fused indexer kernel cannot serve, so omitting it here would
        # make this test refuse for a reason it is not about.
        indexer_rope_interleave=True,
    )
    atom_config = SimpleNamespace(
        hf_config=hf_config,
        tensor_parallel_size=4,
        parallel_config=SimpleNamespace(data_parallel_size=1),
        enable_dp_attention=False,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
        pipeline_parallel_size=1,
        is_multinode_tp=False,
        enable_expert_parallel=False,
        enable_tbo=False,
        enable_tbo_decode=False,
        speculative_config=SimpleNamespace(method="mtp", num_speculative_tokens=4),
        kv_cache_dtype="fp8",
    )
    layer = SimpleNamespace(
        mlp=SimpleNamespace(experts=object()),
        self_attn=SimpleNamespace(indexer=object(), skip_topk=False),
    )
    causal_lm = SimpleNamespace(
        model=SimpleNamespace(layers=[layer], start_layer=0, end_layer=1)
    )
    monkeypatch.setattr(config, "is_plugin_mode", lambda: False)

    monkeypatch.setattr(
        config,
        "envs",
        SimpleNamespace(
            ATOM_MONO_ENABLE=True,
            ATOM_USE_TRITON_MLA_SHUFFLE_KV=False,
            ATOM_MLA_PAGE_SIZE=1,
        ),
    )
    assert module.MonoDecode(causal_lm, atom_config)._mono.enabled

    config.envs.ATOM_MLA_PAGE_SIZE = 2
    assert not module.MonoDecode(causal_lm, atom_config)._mono.enabled

    config.envs.ATOM_MLA_PAGE_SIZE = 1
    config.envs.ATOM_USE_TRITON_MLA_SHUFFLE_KV = True
    assert not module.MonoDecode(causal_lm, atom_config)._mono.enabled

    config.envs.ATOM_USE_TRITON_MLA_SHUFFLE_KV = False
    monkeypatch.setattr(config, "is_plugin_mode", lambda: True)
    assert not module.MonoDecode(causal_lm, atom_config)._mono.enabled


def test_glm_c1_c2_padded_graph_dispatches_q5(monkeypatch):
    import torch

    module = _glm_mono_module()
    samples, active = 16 * 5, 2 * 5
    decode = object.__new__(module.MonoDecode)
    decode._atom_config = SimpleNamespace(
        tensor_parallel_size=4,
        kv_cache_dtype="fp8",
        speculative_config=SimpleNamespace(method="mtp", num_speculative_tokens=4),
        enable_dp_attention=False,
        decode_context_parallel_size=1,
    )
    decode._lm = SimpleNamespace(
        model=SimpleNamespace(
            aux_hidden_state_layers=[], layers=[], start_layer=0, end_layer=0
        )
    )
    seen = []
    decode._mono = SimpleNamespace(
        enabled=True, ready=lambda rows: seen.append(rows) or True
    )
    metadata = SimpleNamespace(
        max_seqlen_q=5,
        slot_mapping=torch.cat(
            (
                torch.arange(active, dtype=torch.int64),
                torch.full((samples - active,), -1, dtype=torch.int64),
            )
        ),
        sparse_kv_indptr=torch.cat(
            (
                torch.arange(active + 1, dtype=torch.int32),
                torch.full((samples - active,), active, dtype=torch.int32),
            )
        ),
    )
    context = SimpleNamespace(is_prefill=False, scheduled_bs=2, running_tokens=samples)
    monkeypatch.setattr(
        module,
        "get_forward_context",
        lambda: SimpleNamespace(
            context=context,
            attn_metadata=metadata,
            ubatch_slices=None,
            kv_cache_data={},
        ),
    )
    monkeypatch.setattr(
        module,
        "shared_sparse_buffer",
        lambda _layers: torch.arange(samples, dtype=torch.int32),
    )
    assert decode.supports(
        torch.arange(samples), torch.arange(samples, dtype=torch.int64), None, None
    )
    assert seen == [samples]

    context.scheduled_bs = 1
    assert decode.supports(
        torch.arange(samples), torch.arange(samples, dtype=torch.int64), None, None
    )
    assert seen == [samples, samples]

    context.scheduled_bs = 4
    assert not decode.supports(
        torch.arange(samples), torch.arange(samples, dtype=torch.int64), None, None
    )
    assert seen == [samples, samples]

    # q2 (MTP1) is not one of GLM5_QUERY_LENGTHS == (1, 4, 5, 6) the kernels
    # are built for -- unlike q4, which the widened gate now admits
    context.scheduled_bs = 2
    metadata.max_seqlen_q = 2
    assert not decode.supports(
        torch.arange(samples), torch.arange(samples, dtype=torch.int64), None, None
    )
    assert seen == [samples, samples]


def test_glm_fp8_fused_576_cache_has_explicit_device_io():
    kernel = (
        Path(__file__).parents[1]
        / "atom"
        / "models"
        / "glm52"
        / "mono"
        / "kernels"
        / "kernel.py"
    ).read_text()
    assert 'cache_fp8 = kv_cache_dtype == "fp8"' in kernel
    assert "slot * (QK_DIM // 4)" in kernel
    assert "_fp8_to_bf16x8(raw[0], raw[1])" in kernel
    assert "_fp8_to_bf16x8(pe_raw[0], pe_raw[1])" in kernel


def test_shared_linear_weight_unshuffle_round_trip():
    import torch

    from atom.mono.weights.layer import _unshuffle_linear_weight

    native = torch.arange(16 * 64, dtype=torch.int32).to(torch.uint8).view(16, 64)
    shuffled = _preshuffle_linear_weight(native)
    shuffled.is_shuffled = True
    restored = _unshuffle_linear_weight(shuffled)
    assert torch.equal(restored, native)

    from atom.mono.weights.packing import pack_a16w4_weight

    assert torch.equal(pack_a16w4_weight(restored), shuffled.reshape(-1))


def test_shared_linear_scale_unshuffle_round_trip():
    import torch

    from atom.mono.weights.layer import _unshuffle_linear_scale

    native = torch.arange(2 * 256 * 16, dtype=torch.int32).to(torch.uint8).view(512, 16)
    shuffled = (
        native.view(16, 2, 16, 2, 2, 4)
        .permute(0, 3, 5, 2, 4, 1)
        .contiguous()
        .view_as(native)
    )
    restored = _unshuffle_linear_scale(shuffled, experts=2, rows=256, groups=16)
    assert torch.equal(restored, native.view(2, 256, 16))

    from atom.mono.weights.packing import pack_a16w4_scale

    assert torch.equal(pack_a16w4_scale(restored), shuffled.reshape(-1))


def test_rejected_kimi_whole_layer_modules_are_absent():
    root = Path(__file__).parents[1] / "atom" / "model_ops" / "monokernel" / "k3"
    rejected = {
        "attn_res.py",
        "kda.py",
        "kda_recurrence.py",
        "kernel.py",
        "mla.py",
        "mla_kernel.py",
        "op.py",
        "torch_fusions.py",
    }
    assert not any((root / name).exists() for name in rejected)


@pytest.mark.skipif(
    not hasattr(__import__("torch"), "float4_e2m1fn_x2"),
    reason="MXFP4 dtype is unavailable",
)
def test_shared_mxfp4_linear_round_trip():
    import copy

    import torch

    from atom.mono.runtime.consensus import MonoUnsupported
    from atom.mono.weights.layer import linear_bf16

    source = torch.randn(256, 256, dtype=torch.bfloat16)
    linear, expected = _preshuffled_mxfp4_linear(source)

    restored = linear_bf16(
        linear,
        name="routed_expert_down_proj",
        logical_rows=256,
        logical_cols=256,
    )

    assert torch.equal(restored, expected)
    linear.weight.is_shuffled = False
    with pytest.raises(MonoUnsupported, match="must be preshuffled"):
        linear_bf16(
            linear,
            name="routed_expert_down_proj",
            logical_rows=256,
            logical_cols=256,
        )
    linear.weight.is_shuffled = True
    bad_scale = copy.copy(linear)
    bad_scale.weight_scale = linear.weight_scale.reshape(-1)[:-1]
    with pytest.raises(MonoUnsupported, match="weight_scale shape .* expected"):
        linear_bf16(
            bad_scale,
            name="routed_expert_down_proj",
            logical_rows=256,
            logical_cols=256,
        )


@pytest.mark.skipif(
    not hasattr(__import__("torch"), "float4_e2m1fn_x2"),
    reason="MXFP4 dtype is unavailable",
)
def test_shared_mxfp4_linear_dequantizes_only_requested_rows(monkeypatch):
    import torch

    from atom.mono.weights import layer as weights

    source = torch.randn(256, 256, dtype=torch.bfloat16)
    linear, expected = _preshuffled_mxfp4_linear(source)
    dequantize = weights.dequantize_mxfp4
    seen = []

    def record_dequantize(packed, scale):
        seen.append((packed.shape, scale.shape))
        return dequantize(packed, scale)

    monkeypatch.setattr(weights, "dequantize_mxfp4", record_dequantize)
    restored = weights.linear_bf16(
        linear,
        name="routed_expert_up_proj",
        logical_rows=256,
        logical_cols=256,
        row_start=96,
        row_count=32,
    )

    assert seen == [(torch.Size([32, 128]), torch.Size([32, 8]))]
    assert torch.equal(restored, expected[96:128])


def test_shared_bf16_linear_is_unchanged():
    import torch

    from atom.mono.weights.layer import linear_bf16

    weight = torch.randn(32, 64, dtype=torch.bfloat16)
    linear = SimpleNamespace(
        input_size=64,
        output_size=32,
        quant_type=SimpleNamespace(name="No"),
        params_dtype=torch.bfloat16,
        weight=weight,
    )

    full = linear_bf16(
        linear,
        name="routed_expert_down_proj",
        logical_rows=32,
        logical_cols=64,
    )
    shard = linear_bf16(
        linear,
        name="routed_expert_up_proj",
        logical_rows=32,
        logical_cols=64,
        row_start=16,
        row_count=16,
    )

    assert full is weight
    assert torch.equal(shard, weight[16:])


def test_atom_expert_storage_matches_consumer_abi():
    import torch

    from atom.models.glm52.mono.kernels.geometry_config import (
        Mxfp4ScaleLayout,
        Mxfp4WeightLayout,
    )
    from atom.mono.weights.layer import (
        LayerWeights,
        prepare_aiter_mxfp4_expert_storage,
        prepare_mxfp4_expert_storage,
    )

    config = SimpleNamespace(name="test", n_experts=2, inter=128, routed_hidden=128)
    tensors = {
        "w_ug": torch.zeros(2 * 2 * 128 * 128 // 2, dtype=torch.uint8),
        "s_ug": torch.zeros(512, 8, dtype=torch.uint8),
        "w_dn": torch.zeros(2 * 128 * 128 // 2, dtype=torch.uint8),
        "s_dn": torch.zeros(256, 8, dtype=torch.uint8),
    }
    tensors["w_ug"].is_shuffled = True
    tensors["w_dn"].is_shuffled = True
    weights = LayerWeights(
        heads=1,
        t=tensors,
        config=config,
        mxfp4_weight_layout=Mxfp4WeightLayout.ATOM,
        mxfp4_scale_layout=Mxfp4ScaleLayout.ATOM,
    )

    prepared = prepare_mxfp4_expert_storage(weights)

    for output, name in zip(prepared, ("w_ug", "s_ug", "w_dn", "s_dn")):
        assert output.data_ptr() != tensors[name].data_ptr()
        if name.startswith("w_"):
            assert output.numel() == tensors[name].numel()
        else:
            assert output.numel() <= tensors[name].numel()
    aiter_prepared = prepare_aiter_mxfp4_expert_storage(weights)
    for output, name in zip(aiter_prepared, ("w_ug", "s_ug", "w_dn", "s_dn")):
        assert output.data_ptr() == tensors[name].data_ptr()
    defaults = LayerWeights(heads=1, t={}, config=config)
    assert defaults.mxfp4_weight_layout is Mxfp4WeightLayout.NATIVE
    assert defaults.mxfp4_scale_layout is Mxfp4ScaleLayout.NATIVE


def test_glm_fused_shared_expert_storage_is_canonicalized():
    import torch

    from atom.models.glm52.mono.kernels.geometry_config import (
        Mxfp4ScaleLayout,
        Mxfp4WeightLayout,
    )
    from atom.mono.weights.layer import (
        LayerWeights,
        prepare_mxfp4_expert_storage,
    )

    config = SimpleNamespace(
        name="glm-test",
        n_experts=2,
        num_shared_experts=1,
        hidden=128,
        inter=128,
        routed_hidden=None,
    )
    physical_experts = 3
    tensors = {
        "w_ug": torch.zeros(physical_experts * 2 * 128 * 128 // 2, dtype=torch.uint8),
        "s_ug": torch.zeros(768, 8, dtype=torch.uint8),
        "w_dn": torch.zeros(physical_experts * 128 * 128 // 2, dtype=torch.uint8),
        "s_dn": torch.zeros(512, 8, dtype=torch.uint8),
    }
    tensors["w_ug"].is_shuffled = True
    tensors["w_dn"].is_shuffled = True
    weights = LayerWeights(
        heads=1,
        t=tensors,
        config=config,
        mxfp4_weight_layout=Mxfp4WeightLayout.ATOM,
        mxfp4_scale_layout=Mxfp4ScaleLayout.ATOM,
        physical_experts=physical_experts,
    )

    prepared = prepare_mxfp4_expert_storage(weights)

    for output, name in zip(prepared, ("w_ug", "s_ug", "w_dn", "s_dn")):
        assert output.data_ptr() != tensors[name].data_ptr()
        if name.startswith("w_"):
            assert output.numel() == tensors[name].numel()
        else:
            assert output.numel() <= tensors[name].numel()


def test_atom_mxfp4_indices_cover_kimi_expert_storage():
    from atom.mono.plan.tiles import (
        atom_mxfp4_scale_index,
        atom_mxfp4_weight_index,
    )

    for rows, k_size in ((768, 3584), (3584, 384)):
        weight_indices = {
            atom_mxfp4_weight_index(row_group, k_chunk, lane, step, k_size)
            for row_group in range(rows // 16)
            for k_chunk in range(k_size // 128)
            for lane in range(64)
            for step in range(4)
        }
        assert weight_indices == set(range(rows * k_size // 8))

        groups = k_size // 32
        padded_groups = (groups + 7) // 8 * 8
        scale_indices = {
            atom_mxfp4_scale_index(row, group, groups)
            for row in range(rows)
            for group in range(groups)
        }
        assert len(scale_indices) == rows * groups
        assert max(scale_indices) < rows * padded_groups


def test_glm_kernel_routes_every_rope_load_through_the_dtype_switch():
    """The RoPE table dtype is a kernel parameter, so no load may pin one.

    The vendored kernel defaults to ``rope_dtype="fp32"`` and selects the load
    width once, in ``ld_rope``. A raw ``ld_f32``/``ld_bf16`` on the tables
    would silently read ATOM's BF16 cache at the wrong width for whichever
    half of the switch it skipped -- which is not an error anywhere, just
    wrong RoPE.
    """
    kernel = (
        Path(__file__).parents[1]
        / "atom"
        / "models"
        / "glm52"
        / "mono"
        / "kernels"
        / "kernel.py"
    ).read_text()
    for table in ("rope_cos", "rope_sin"):
        for loader in ("ld_f32", "ld_bf16"):
            assert f"{loader}(_rsrc({table})" not in kernel
        assert len(re.findall(rf"ld_rope\(\s*_rsrc\({table}\)", kernel)) == 3
    assert 'if const_expr(rope_dtype == "bf16"):' in kernel


def test_glm_down_index_form_follows_units_a_wave():
    """The routed down keeps main's vector unit indices where a wave owns whole
    samples or walks at most ``DOWN_VECTOR_INDEX_UNITS`` units, and takes them on
    scalars past it (where the vector copies, held across the tile loop, spill)."""
    tp4, tp8 = glm5_tp_config(4).inter, GLM5_CONFIG.inter
    units = {
        (tp, s): glm_layout.down_units_per_wave(s, inter, True)
        for tp, inter in ((4, tp4), (8, tp8))
        for s in (1, 2, 5, 6, 10)
    }
    assert units == {
        (4, 1): 9, (4, 2): 18, (4, 5): 45, (4, 6): 54, (4, 10): 90,
        (8, 1): 5, (8, 2): 9, (8, 5): 23, (8, 6): 27, (8, 10): 45,
    }  # fmt: skip
    vector = {
        (tp, s): glm_layout.down_index_vector(s, inter, True)
        for tp, inter in ((4, tp4), (8, tp8))
        for s in (1, 2, 4, 5, 6, 8, 10, 12)
    }
    scalar = {key for key, is_vector in vector.items() if not is_vector}
    assert scalar == {(4, 5), (4, 6), (4, 10), (8, 10)}
    for s in (4, 8, 12):
        assert glm_layout.down_shared_hoisted(s, True)
        assert not glm_layout.down_shared_hoisted(s, True, dn_shared_hoist=False)


def test_glm_qkv_prefetch_first_within_its_vgpr_budget():
    """The input projection's tile is 6 samples, 8 only in the build it was
    measured in: exactly 8 rows on block-FP8 attention at TP8 outside the
    in-launch indexer. Every other attention format (FP8 PTPC, BF16), TP4 and
    the in-launch indexer keep main's 6. At the tile a build uses, it issues
    its weights before the input norm up to that many samples, unless the
    weights and the held x exceed ``QKV_PREFETCH_FIRST_VGPRS`` (the BF16
    attention from six samples)."""
    tp8 = glm5_tp_config(8).local_heads
    tp4 = glm5_tp_config(4).local_heads
    assert tp8 == glm_layout.WAVES != tp4
    block_fp8 = AttentionWeight.FP8_BLOCK128

    def tile(samples, attention, heads, with_indexer=False):
        return glm_layout.qkv_sample_tile_for(
            samples, with_indexer, attention is block_fp8, heads
        )

    builds = [
        (samples, attention, heads, with_indexer)
        for samples in range(1, 13)
        for attention in AttentionWeight
        for heads in (tp8, tp4)
        for with_indexer in (False, True)
    ]
    assert {tile(*build) for build in builds} == {6, 8}
    assert [build for build in builds if tile(*build) == 8] == [
        (8, block_fp8, tp8, False)
    ]
    # 10 and 12 rows keep main's 6+4 / 6+6 tiles.
    for samples in (10, 12):
        assert (
            glm_layout.qkv_sample_tile_rows(
                samples, False, tile(samples, block_fp8, tp8)
            )
            == 6
        )

    def first(samples, attention, heads=tp8, with_indexer=False):
        bf16_rows = attention is AttentionWeight.BF16_ABSORB_FP8
        bf16 = bf16_rows or attention is AttentionWeight.BF16
        k_chunks = 1 if bf16 else 2
        return glm_layout.qkv_prefetch_first(
            samples,
            bf16_rows,
            k_chunks,
            tile(samples, attention, heads, with_indexer),
        )

    six = [1, 2, 3, 4, 5, 6]
    assert [s for s in range(1, 13) if first(s, block_fp8)] == six + [8]
    assert [s for s in range(1, 13) if first(s, block_fp8, tp4)] == six
    assert [s for s in range(1, 13) if first(s, block_fp8, with_indexer=True)] == six
    for heads in (tp8, tp4):
        assert [
            s for s in range(1, 13) if first(s, AttentionWeight.FP8_PTPC, heads)
        ] == six
    for attention in (AttentionWeight.BF16, AttentionWeight.BF16_ABSORB_FP8):
        assert [s for s in range(1, 13) if first(s, attention)] == [1, 2, 3, 4, 5]
    budget = glm_layout.QKV_PREFETCH_FIRST_VGPRS
    assert glm_layout.qkv_prefetch_vgprs(5, True, 1, 6) <= budget
    assert glm_layout.qkv_prefetch_vgprs(6, True, 1, 6) > budget
    assert glm_layout.qkv_prefetch_vgprs(8, False, 2, 8) <= budget


def test_glm_q_b_and_o_staging_words():
    """q_b's and o's staged activations, the X region's terms: an FP8 byte a
    value under PTPC, a BF16 pair a word otherwise."""
    heads = glm5_tp_config(4).local_heads
    for samples in (1, 6, 12):
        for ptpc, per_word in ((True, 4), (False, 2)):
            assert (
                glm_layout.q_b_stage_words(samples, ptpc) * per_word
                == samples * glm_layout.Q_LORA
            )
            assert (
                glm_layout.o_stage_words(samples, heads, ptpc) * per_word
                == samples * heads * glm_layout.V_DIM
            )


def _glm_work_words(
    samples,
    tp,
    attention,
    *,
    sample_tile=None,
    with_indexer=False,
    index_max_seq=4096,
    indexer_cp=False,
):
    """The static LDS words ``build_glm5_monokernel`` sizes for one build, from
    the same ``lds_arena`` it calls; ``sample_tile`` overrides the input
    projection's tile the build would take."""
    cfg = glm5_tp_config(tp)
    bf16_rows = attention is AttentionWeight.BF16_ABSORB_FP8
    ptpc = attention is AttentionWeight.FP8_PTPC
    if sample_tile is None:
        tile = glm_layout.qkv_sample_tile_for(
            samples,
            with_indexer,
            attention is AttentionWeight.FP8_BLOCK128,
            cfg.local_heads,
        )
        sample_tile = glm_layout.qkv_sample_tile_rows(samples, bf16_rows, tile)
    return glm_layout.lds_arena(
        samples,
        cfg.local_heads,
        2048,
        output_heads=cfg.local_heads,
        sample_tile=sample_tile,
        with_indexer=with_indexer,
        index_max_seq=index_max_seq,
        indexer_cp=indexer_cp,
        attention_ptpc=ptpc,
        absorb_ptpc=ptpc or bf16_rows,
        inter=cfg.inter,
        native_fp4_mfma=True,
        expert_mxfp4=True,
        moe_dedup=False,
    )["WORK_WORDS"]


def test_glm_lds_arena_fits_every_served_build():
    """The input-projection tile each build takes (8 samples on block-FP8
    attention at TP8, 6 elsewhere) and TP8's 64-key split tiles at 8 rows fit
    the static LDS budget in every build mono serves: TP8 and TP4 on
    the external indexer at every attention format, and the TP4 in-launch
    indexer (FP8 PTPC, CP on and off), at every launch width the kernel takes
    (1-12 samples)."""
    from atom.models.glm52.mono.config import FUSED_INDEX_MAX_SEQ

    budget = glm_layout.LDS_BUDGET_WORDS
    # 64-key split tiles at TP8 only up to 4 samples and at exactly 8.
    assert [s for s in range(1, 13) if glm_layout.sparse_keys_per_task(s, 8) == 64] == [
        1,
        2,
        3,
        4,
        8,
    ]
    for samples in range(1, 13):
        for tp in (8, 4):
            for attention in AttentionWeight:
                assert _glm_work_words(samples, tp, attention) <= budget
        for indexer_cp in (False, True):
            for index_max_seq in (glm_layout.INDEX_SEG, FUSED_INDEX_MAX_SEQ):
                assert (
                    _glm_work_words(
                        samples,
                        4,
                        AttentionWeight.FP8_PTPC,
                        with_indexer=True,
                        index_max_seq=index_max_seq,
                        indexer_cp=indexer_cp,
                    )
                    <= budget
                )
    # Why the in-launch indexer keeps the 6-sample tile: 8 overflows at 8 rows.
    assert (
        _glm_work_words(
            8,
            4,
            AttentionWeight.FP8_PTPC,
            sample_tile=8,
            with_indexer=True,
            index_max_seq=glm_layout.INDEX_SEG,
        )
        > budget
    )


def test_glm_mono_kernel_is_always_built_for_atom_bf16_rope_tables():
    """Every ATOM construction of the kernel must ask for BF16 RoPE tables.

    ATOM hands ``forward`` the model's ``attn.rotary_emb.{cos,sin}_cache``,
    which are BF16, while the vendored ``Glm5MonoKernel`` defaults to FP32 and
    validates what it is given (``glm/op.py``). A site that omits
    ``rope_dtype="bf16"`` therefore raises on its first forward, which is a
    GPU-only failure -- catch it here instead. ``Glm5TP4MonoKernel`` pins the
    value for its subclass and accepts no argument, so it is checked at its
    own ``super().__init__`` call rather than at its call sites.
    """
    root = Path(__file__).parents[1]
    tp4_op = (
        root / "atom" / "models" / "glm52" / "mono" / "kernels" / "tp4_op.py"
    ).read_text()
    assert 'rope_dtype="bf16"' in tp4_op

    direct = []
    for source in (*(root / "atom").rglob("*.py"), *(root / "tests").rglob("*.py")):
        text = source.read_text()
        if "Glm5MonoKernel" not in text:
            continue
        tree = ast.parse(text)
        # `Glm5MonoKernel` is imported under a local alias in at least one
        # bench script, so resolve names before matching calls.
        aliases = {
            name.asname or name.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            for name in node.names
            if name.name == "Glm5MonoKernel"
        }
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            callee = node.func
            name = (
                callee.attr
                if isinstance(callee, ast.Attribute)
                else getattr(callee, "id", None)
            )
            if name not in aliases:
                continue
            keywords = {
                keyword.arg: keyword.value
                for keyword in node.keywords
                if keyword.arg is not None
            }
            value = keywords.get("rope_dtype")
            direct.append(
                (
                    str(source.relative_to(root)),
                    node.lineno,
                    value.value if isinstance(value, ast.Constant) else None,
                )
            )

    assert direct, "no direct Glm5MonoKernel construction found -- did it get renamed?"
    assert [entry for entry in direct if entry[2] != "bf16"] == []


def test_glm_native_boundary_reduces_deferred_tp_partial():
    adapter = (
        Path(__file__).parents[1] / "atom" / "models" / "glm52" / "mono" / "runner.py"
    ).read_text()
    assert (
        "if residual is not None and layer.input_layernorm.fused_allreduce:" in adapter
    )
    assert "get_tp_group().all_reduce(hidden, ca_fp8_quant=False)" in adapter
