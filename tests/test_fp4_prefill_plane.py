# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""How big a logits plane the FP4 prefill needs, that the sparse MLA builder
sizes its one logits workspace to the larger of it and the decode plane, and
that the FP4 prefill bands against the whole workspace. And what the plane shrinks
to where the launches of `ATOM_INDEX_SCORE_TOPK_PREFILL` leave no logits in it, and
that those of `ATOM_INDEX_SCORE_TOPK_DECODE` find room in it.

`_fp4_prefill_plane_capacity` sizes the FP4 prefill's plane (up to the logits
budget per GPU, counted against the KV pool); `__init__` allocates one plane of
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
    decode_topk_fp4 = load("atom.model_ops.index_stream.decode_topk_fp4")
    index_stream = load("atom.model_ops.index_stream")
    prefill_topk_fp4 = load("atom.model_ops.index_stream.prefill_topk_fp4")

Builder = aiter_mla.AiterMLAMetadataBuilder

# Not a multiple of the plane's 64-column row alignment, so a plane sized at
# the aligned width instead of the raw model length would show.
MAX_MODEL_LEN = (1 << 20) + 3
MAX_TOKENS = 16384


def _builder(*, fp4=True, kpool=1, dcp=1):
    return SimpleNamespace(
        _indexer_fp4=fp4,
        index_kpool=kpool,
        dcp_world_size=dcp,
        max_num_batched_tokens=MAX_TOKENS,
        model_runner=SimpleNamespace(
            config=SimpleNamespace(max_model_len=MAX_MODEL_LEN)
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


def _init_planes(monkeypatch, max_bs, pcp_world=1, num_spec_tokens=0, **settings):
    """Run AiterMLAMetadataBuilder.__init__ for an FP4 index cache at DCP 1
    up to the layer wiring after the logits plane. The base builder's
    __init__ pins host buffers, which a CPU runner cannot; AITER's work
    buffer sizes and the attention kernels' head widths are stood in for."""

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
        "get_pcp_world_size": lambda: pcp_world,
        "mla_dense_min_query_heads": lambda *a: 16,
        "mla_dcp_persistent_width": lambda *a, **k: None,
        "mla_dcp_sparse_prefill_uses_nonps": lambda *a: False,
        "sparse_indexer_fp4_enabled": lambda *a, **k: True,
        "kv_cache_torch_dtype": lambda dtype: torch.bfloat16,
        "CpuGpuBuffer": _Buffer,
    }.items():
        monkeypatch.setattr(aiter_mla, name, value)
    monkeypatch.setattr(aiter_mla.CommonAttentionBuilder, "__init__", base_init)
    monkeypatch.setattr(Builder, "_persistent_work_buffer_sizes", lambda *a: sizes)
    monkeypatch.setattr(Builder, "_sparse_prefill_work_info", lambda *a: sizes)
    monkeypatch.setattr(Builder, "_sparse_mtp_work_buffer_sizes", lambda *a: sizes)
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
        **settings,
    )
    runner = SimpleNamespace(
        config=config,
        device="cpu",
        max_bs=max_bs,
        max_num_batched_tokens=INIT_TOKENS,
        block_size=64,
        num_spec_tokens=num_spec_tokens,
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


# ---- ATOM_INDEX_SCORE_TOPK_PREFILL: no logits, so no plane of them
PRODUCER = {"kv_connector": "mooncake", "kv_role": "kv_producer"}


@pytest.fixture
def launches(monkeypatch):
    """The switch on, and launches that take the server unless told otherwise."""
    # The builder imports them by name when it is made.
    for module in (index_stream, prefill_topk_fp4):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    def serve(why=None, elements=lambda rows, requests: 32 * rows + requests):
        monkeypatch.setenv("ATOM_INDEX_SCORE_TOPK_PREFILL", "1")
        monkeypatch.setattr(prefill_topk_fp4, "config_refusal", lambda *a: why)
        monkeypatch.setattr(prefill_topk_fp4, "workspace_elements", elements)

    return serve


def _served(monkeypatch, max_bs, transfer=None, **settings):
    settings = {"tensor_parallel_size": 1, "index_cache_layout": "mfma"} | settings
    return _init_planes(monkeypatch, max_bs, kv_transfer_config=transfer, **settings)


def test_the_launches_storage_takes_the_place_of_the_logits(monkeypatch, launches):
    launches()
    # Room for one launch of the step's 64 rows, of as many requests as run at once, 32
    # at most; decode rows keep their own front of it, which can be the larger part.
    for max_bs, requests in ((4, 4), (15, 15), (40, 32)):
        builder, made = _served(monkeypatch, max_bs)
        decode, storage = max_bs * INIT_MODEL_LEN, 32 * INIT_TOKENS + requests
        assert made == [max(decode, storage)] and made[0] < INIT_TOKENS * INIT_MODEL_LEN
        assert builder.index_prefill_logits_workspace.capacity == made[0]
        assert builder.index_logits_workspace.capacity == decode


def test_a_prefill_only_server_needs_no_decode_plane(monkeypatch, launches):
    launches()
    storage = 32 * INIT_TOKENS + 32
    builder, made = _served(monkeypatch, 128, PRODUCER)
    assert made == [storage]
    # A decode step it might still run is cut into bands of what there is.
    decode = builder.index_logits_workspace
    assert decode.capacity == storage and decode.logits_rows(128, INIT_MODEL_LEN) == 16
    for transfer in (None, {**PRODUCER, "kv_role": "kv_consumer"}):
        assert _served(monkeypatch, 128, transfer)[1] == [128 * INIT_MODEL_LEN]


@pytest.mark.parametrize(
    "needed, held", [(1, INIT_MODEL_LEN), (5000, 5000), (1 << 40, 8192)]
)
def test_the_storage_stays_between_a_row_and_the_plane(needed, held):
    """More than the logits would take is never held: such a step takes several
    launches. A step too small for them scores its logits, a row at a time at worst."""
    kernels = SimpleNamespace(workspace_elements=lambda rows, requests: needed)
    config = SimpleNamespace(max_model_len=INIT_MODEL_LEN)
    builder = SimpleNamespace(
        _prefill_topk_fp4=kernels,
        max_bs=4,
        max_num_batched_tokens=INIT_TOKENS,
        model_runner=SimpleNamespace(config=config),
    )
    assert Builder._prefill_topk_capacity(builder, 8192) == held


@pytest.mark.parametrize("change", ["off", "refused", "tp", "layout"])
def test_the_plane_stays_where_the_launches_do_not_serve(monkeypatch, launches, change):
    launches("no kernels for it" if change == "refused" else None)
    settings = {
        "tp": {"tensor_parallel_size": 2},
        "layout": {"index_cache_layout": "preshuffle"},
    }.get(change, {})
    if change == "off":
        monkeypatch.setenv("ATOM_INDEX_SCORE_TOPK_PREFILL", "0")
    builder, made = _served(monkeypatch, 4, PRODUCER, **settings)
    assert made == [INIT_TOKENS * INIT_MODEL_LEN]
    assert builder.index_logits_workspace.capacity == 4 * INIT_MODEL_LEN


def test_a_pcp_rank_bands_against_a_plane_of_its_rows(monkeypatch, launches):
    """The launches do not take a PCP rank's rows, so its plane must hold as many of
    them as it does without the switch, not what one launch works in."""
    launches(elements=lambda rows, requests: 2 * INIT_MODEL_LEN)
    builder, made = _served(monkeypatch, 4, PRODUCER, pcp_world=2)
    assert builder._prefill_topk_fp4 is None
    assert made == [INIT_TOKENS // 2 * INIT_MODEL_LEN]
    assert _served(monkeypatch, 4, PRODUCER)[1] == [2 * INIT_MODEL_LEN]


# ---- ATOM_INDEX_SCORE_TOPK_DECODE: launches that work where the logits would lie
@pytest.mark.parametrize("each", [1, 5000], ids=["less than logits", "more"])
@pytest.mark.parametrize("max_bs, num_spec_tokens", [(4, 0), (13, 6), (40, 6)])
def test_decode_launches_work_at_the_front_of_the_plane(
    monkeypatch, max_bs, num_spec_tokens, each
):
    """The plane of logits stays, for the steps they do not take; it grows only where
    the model is so short that they need more than that."""
    for module in (index_stream, decode_topk_fp4):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    installed = []
    monkeypatch.setenv("ATOM_INDEX_SCORE_TOPK_DECODE", "1")
    monkeypatch.setattr(decode_topk_fp4, "config_refusal", lambda *a: None)
    monkeypatch.setattr(decode_topk_fp4, "install", lambda *a: installed.append(a[1]))
    monkeypatch.setattr(decode_topk_fp4, "workspace_elements", lambda rows: each * rows)
    settings = {
        "dspark": SimpleNamespace(confidence_schedule=False),
        "num_spec_tokens": num_spec_tokens,
    }
    builder, made = _served(monkeypatch, max_bs, **settings)
    rows = max_bs * (num_spec_tokens + 1)
    decode, prefill = rows * INIT_MODEL_LEN, INIT_TOKENS * INIT_MODEL_LEN
    # Its kernels take steps of 128 rows at most.
    work = each * min(rows, 128)
    assert made == [max(decode, prefill, work)]
    assert installed == [num_spec_tokens + 1]
    assert builder.index_logits_workspace.capacity == decode
    plane = builder.index_prefill_logits_workspace.packed_logits()
    assert builder._decode_topk_workspace.numel() == work
    assert builder._decode_topk_workspace.data_ptr() == plane.data_ptr()
    monkeypatch.setenv("ATOM_INDEX_SCORE_TOPK_DECODE", "0")
    builder, made = _served(monkeypatch, max_bs, **settings)
    assert made == [max(decode, prefill)] and builder._decode_topk_fp4 is None
