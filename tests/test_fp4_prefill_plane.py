# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""How big a logits plane the FP4 prefill needs, that the sparse MLA builder
sizes its one logits workspace to the larger of it and the decode plane, and
that the FP4 prefill bands against the whole workspace.

`_fp4_prefill_plane_capacity` sizes the FP4 prefill's plane (up to the logits
budget per GPU, counted against the KV pool; under the prefill indexer's TP
split, a TP rank's share of the rows); `__init__` allocates one plane of
the larger of it and the decode plane, the decode rows cut to their own
capacity's front of it; `_prefill_fp4_rows` decides which plane the prefill
rows are banded against. A wrong answer is silent: an FP8-index deployment
would lose that memory for nothing, an FP4 one sized off the decode plane alone
would fall back to bands sized by it, and a decode view of the whole plane would
change the decode bands and the mono indexer's served widths. These pin all
three.

The methods run unbound on stubs carrying only the attributes they read, and
`__init__` runs on stand-ins up to the wiring after the plane, so the code under
test is the shipped code. `aiter_mla` is loaded against AITER's stand-ins on a
host without a GPU (the CPU job), and with the real AITER on a GPU host.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

with atom_without_aiter() as load:
    aiter_mla = load("atom.model_ops.attentions.aiter_mla")
    chunk = load("atom.model_ops.sparse_indexer_chunk")

Builder = aiter_mla.AiterMLAMetadataBuilder

# Not a multiple of the plane's 64-column row alignment, so a plane sized at
# the aligned width instead of the raw model length would show.
MAX_MODEL_LEN = (1 << 20) + 3
MAX_TOKENS = 16384


def _builder(*, fp4=True, kpool=1, dcp=1, tp_world=1, max_model_len=MAX_MODEL_LEN):
    return SimpleNamespace(
        _indexer_fp4=fp4,
        index_kpool=kpool,
        dcp_world_size=dcp,
        _index_prefill_tp_world=tp_world,
        max_num_batched_tokens=MAX_TOKENS,
        model_runner=SimpleNamespace(
            config=SimpleNamespace(max_model_len=max_model_len)
        ),
    )


@pytest.fixture
def pcp(monkeypatch):
    def set_world(n):
        monkeypatch.setattr(aiter_mla, "get_pcp_world_size", lambda: n)

    set_world(1)
    return set_world


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"fp4": False}, id="fp8-index"),
        pytest.param({"kpool": 4}, id="pooled-indexer"),
        pytest.param({"dcp": 2}, id="dcp"),
    ],
)
def test_no_plane_outside_fp4_plain_tp(pcp, kwargs):
    assert Builder._fp4_prefill_plane_capacity(_builder(**kwargs)) == 0


@pytest.mark.parametrize("pcp_world", [1, 2])
def test_fp4_plane_holds_a_steps_rows_at_the_raw_model_length(pcp, pcp_world):
    pcp(pcp_world)
    rows = -(-MAX_TOKENS // pcp_world)
    got = Builder._fp4_prefill_plane_capacity(_builder())
    # A step's rows (a PCP rank's), as many as the logits budget allows, each
    # the raw model length wide.
    assert got == chunk.logits_rows(rows, MAX_MODEL_LEN) * MAX_MODEL_LEN
    assert got % MAX_MODEL_LEN == 0 and got > 0


# Narrow enough that the logits budget holds a TP-8 rank's share of a step's
# rows but not the whole step's, so the split's smaller plane shows.
SPLIT_MODEL_LEN = 1 << 17


@pytest.mark.parametrize("tp_world", [1, 2, 8])
def test_fp4_plane_holds_a_tp_ranks_share_under_the_split(pcp, tp_world):
    # Under the TP split a rank scores at most a cdiv of the step's rows
    # (`_prefill_fp4_row_split`), so the plane holds that many, not the step.
    rows = -(-MAX_TOKENS // tp_world)
    got = Builder._fp4_prefill_plane_capacity(
        _builder(tp_world=tp_world, max_model_len=SPLIT_MODEL_LEN)
    )
    assert got == chunk.logits_rows(rows, SPLIT_MODEL_LEN) * SPLIT_MODEL_LEN
    unsplit = Builder._fp4_prefill_plane_capacity(
        _builder(max_model_len=SPLIT_MODEL_LEN)
    )
    if tp_world == 8:
        assert chunk.logits_rows(MAX_TOKENS, SPLIT_MODEL_LEN) > rows
        assert got == rows * SPLIT_MODEL_LEN < unsplit
    elif tp_world == 1:
        assert got == unsplit


def test_fp4_prefill_bands_against_its_own_plane(monkeypatch):
    seen = {}

    def record(ends, width, workspace, *args, **kwargs):
        seen["workspace"] = workspace
        return "rows"

    monkeypatch.setattr(aiter_mla, "fp4_rows", record)
    monkeypatch.setattr(aiter_mla, "Fp4MqaRaggedMetadata", lambda *a: a)
    prefill_plane, decode_plane = object(), object()
    builder = SimpleNamespace(
        dcp_world_size=1,
        index_prefill_logits_workspace=prefill_plane,
        index_logits_workspace=decode_plane,
        index_n_heads=32,
        model_runner=SimpleNamespace(
            block_size=64, config=SimpleNamespace(index_cache_layout=None)
        ),
    )
    metadata = SimpleNamespace(block_tables=object())
    out = Builder._prefill_fp4_rows(builder, None, 0, metadata, None, 0, None)
    assert out == "rows"
    assert seen["workspace"] is prefill_plane


# `__init__` on the CPU, up to the plane: a small FP4 model whose prefill plane
# is a step's 64 rows at the model length, 8,192 elements.
INIT_MODEL_LEN = 128
INIT_TOKENS = 64


class _Stop(Exception):
    pass


class _Layers:
    """`static_forward_context`: walked to wire the layers right after the
    plane is sized, where nothing more is needed."""

    def values(self):
        raise _Stop


class _Buffer:
    """`CpuGpuBuffer` without the pinned host copy a CPU runner cannot make."""

    def __init__(self, *size, dtype, device, publication_group=None):
        self.cpu = self.gpu = torch.zeros(*size, dtype=dtype)
        self.np = self.cpu.numpy()

    def copy_to_gpu(self, *args, **kwargs):
        pass


def _init_planes(monkeypatch, max_bs, tp_world=1):
    """Run AiterMLAMetadataBuilder.__init__ for an FP4 index cache at DCP 1
    up to the layer wiring after the logits plane, the run's prefill TP split
    width `tp_world`. The base builder's __init__ pins host buffers, which a
    CPU runner cannot; AITER's work buffer sizes, the attention kernels' head
    widths and the split's width and startup gather (read through AITER's TP
    group) are stood in for."""

    def base_init(self, runner):
        self.model_runner = runner
        self.device = runner.device
        self.max_bs = runner.max_bs
        self.max_num_batched_tokens = runner.max_num_batched_tokens
        self.max_num_blocks_per_seq = self.block_table_cols = INIT_MODEL_LEN
        self.num_attention_heads = 16

    sizes = ((1, torch.int32),) * 6
    for name, value in {
        "get_dcp_world_size": lambda: 1,
        "get_dcp_rank": lambda: 0,
        "get_pcp_world_size": lambda: 1,
        "mla_dense_min_query_heads": lambda *a: 16,
        "mla_dcp_persistent_width": lambda *a, **k: None,
        "mla_dcp_sparse_prefill_uses_nonps": lambda *a: False,
        "sparse_indexer_fp4_enabled": lambda *a, **k: True,
        "kv_cache_torch_dtype": lambda dtype: torch.bfloat16,
        "CpuGpuBuffer": _Buffer,
        "tp_indexer_qsplit_world": lambda config, **kwargs: tp_world,
        "warm_qsplit_gather": lambda *args: None,
    }.items():
        monkeypatch.setattr(aiter_mla, name, value)
    # The builder imports get_tp_group at call time when it splits.
    monkeypatch.setitem(
        sys.modules,
        "aiter.dist.parallel_state",
        SimpleNamespace(get_tp_group=lambda: None),
    )
    monkeypatch.setattr(aiter_mla.CommonAttentionBuilder, "__init__", base_init)
    monkeypatch.setattr(Builder, "_persistent_work_buffer_sizes", lambda *a: sizes)
    monkeypatch.setattr(Builder, "_sparse_prefill_work_info", lambda *a: sizes)
    # Imports the DCP kernels before it finds no DCP.
    monkeypatch.setattr(Builder, "_resolve_dcp_sparse_prefill_mode", lambda *a: "q")
    monkeypatch.setenv("ATOM_MLA_PAGE_SIZE", "1")
    made = []

    class Allocated(aiter_mla.LogitsWorkspace):
        def __init__(self, capacity, device):
            made.append(capacity)
            super().__init__(capacity, device)

    monkeypatch.setattr(aiter_mla, "LogitsWorkspace", Allocated)
    hf_config = SimpleNamespace(
        index_topk=8, index_kpool=1, index_n_heads=32, index_head_dim=128
    )
    config = SimpleNamespace(
        max_model_len=INIT_MODEL_LEN,
        max_num_batched_tokens=INIT_TOKENS,
        kv_cache_dtype="bf16",
        index_cache_dtype="fp4",
        mla_kv_format=None,
        attn_prefill_chunk_size=0,
        compilation_config=SimpleNamespace(static_forward_context=_Layers()),
        hf_config=hf_config,
    )
    runner = SimpleNamespace(
        config=config,
        device="cpu",
        max_bs=max_bs,
        max_num_batched_tokens=INIT_TOKENS,
        block_size=64,
        num_spec_tokens=0,
        has_mla_indexer=True,
        forward_vars={},
    )
    builder = object.__new__(Builder)
    with pytest.raises(_Stop):
        builder.__init__(runner)
    return builder, made


@pytest.mark.parametrize("max_bs", [4, 128], ids=["decode-smaller", "decode-larger"])
def test_one_plane_of_the_larger_decode_a_view_of_its_front(monkeypatch, max_bs):
    builder, made = _init_planes(monkeypatch, max_bs)
    decode = max_bs * INIT_MODEL_LEN
    prefill = INIT_TOKENS * INIT_MODEL_LEN
    assert prefill == 8192
    # One allocation, of the larger plane; the FP4 prefill bands against all
    # of it.
    assert made == [max(decode, prefill)]
    plane = builder.index_prefill_logits_workspace
    assert plane.capacity == max(decode, prefill)
    # Decode rows keep a decode plane's capacity, so their bands and the mono
    # indexer's widths are those of a plane sized for decode alone.
    view = builder.index_logits_workspace
    assert view.capacity == decode and view.nbytes == 4 * decode
    assert view.packed_logits().data_ptr() == plane.packed_logits().data_ptr()


@pytest.mark.parametrize("tp_world", [1, 8], ids=["no-split", "tp8-split"])
def test_init_sizes_the_prefill_plane_by_the_split(monkeypatch, tp_world):
    # Under the TP split a rank's prefill rows are a cdiv of the step's, so the
    # one plane shrinks with them while the decode view keeps its own size.
    builder, made = _init_planes(monkeypatch, 4, tp_world)
    assert builder._index_prefill_tp_world == tp_world
    decode = 4 * INIT_MODEL_LEN
    prefill = -(-INIT_TOKENS // tp_world) * INIT_MODEL_LEN
    assert prefill == {1: 8192, 8: 1024}[tp_world]
    assert made == [max(decode, prefill)]
    assert builder.index_prefill_logits_workspace.capacity == max(decode, prefill)
    assert builder.index_logits_workspace.capacity == decode
