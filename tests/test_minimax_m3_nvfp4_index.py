# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3's NVFP4 index (``--index-cache-dtype nvfp4``) beside the NVFP4 K/V pool on
gfx1250: what startup admits, and what aiter's scorers are handed. AITER and Triton are
stand-ins; the pages, the write and the layer are in
tests/test_minimax_m3_nvfp4_pool_attention.py."""

import sys
import types
from types import SimpleNamespace

import pytest
import torch

import atom.config as config_module
from atom.model_ops.minimax_m3.index_buffers import allocate_index_scorers
from atom.models.minimax_m3.config import validate_runtime_config
from tests.aiter_stub import atom_without_aiter
from tests.test_minimax_m3_mxfp4_cache import _m3, sparse_hf
from tests.test_minimax_m3_mxfp4_cache import check as check_without_the_pool

BLOCK, D, KV_HEADS = 128, 128, 4
PAGE_BYTES = BLOCK * (D // 2 + D // 16)
NVFP4 = {"kv_cache_dtype": "nvfp4", "index_cache_dtype": "nvfp4"}


@pytest.fixture(autouse=True)
def aiter_s_limit(monkeypatch):
    """aiter's module that says how many query rows of a request it scores."""
    scorer = types.ModuleType("aiter.ops.flydsl.index_score_decode")
    scorer.MAX_ROWS = 32
    monkeypatch.setitem(sys.modules, scorer.__name__, scorer)


@pytest.fixture
def check(monkeypatch):
    """`validate_runtime_config` with the pool on, on M3.1 at TP1 with a draft of
    ``tokens`` and a gfx1250 GPU."""
    chip = types.ModuleType("aiter.jit.utils.chip_info")  # the CPU job has no aiter
    chip.get_gfx_runtime = lambda: "gfx1250"
    monkeypatch.setitem(sys.modules, chip.__name__, chip)
    monkeypatch.setenv("ATOM_M3_SPARSE_KV_NVFP4", "1")
    monkeypatch.setattr(config_module, "is_plugin_mode", lambda: False)

    def run(tokens=7, **fields):
        draft = SimpleNamespace(num_speculative_tokens=tokens, draft_kv_dtype="bf16")
        config = {
            "kv_cache_dtype": "fp8",
            "index_cache_dtype": "nvfp4",
            "kv_cache_block_size": BLOCK,
            "torch_dtype": torch.bfloat16,
            "kv_transfer_config": {},
            "decode_context_parallel_size": 1,
            "prefill_context_parallel_size": 1,
            "tensor_parallel_size": 1,
            "enable_dp_attention": False,
            "sequence_parallel_size": 1,
            "speculative_config": draft if tokens else None,
            "hf_config": SimpleNamespace(
                num_attention_heads=64,
                num_key_value_heads=KV_HEADS,
                sparse_attention_config={"sparse_attention_freq": [1, 1]},
            ),
        }
        validate_runtime_config(SimpleNamespace(**{**config, **fields}))

    return run


@pytest.mark.parametrize(
    "fields",
    [
        {},  # 4 index heads x 8 query tokens: aiter's 32
        {"tokens": 0},
        {"tensor_parallel_size": 4, "tokens": 31},  # one index head a rank
    ],
)
def test_it_runs_beside_the_nvfp4_pool(check, fields):
    check(**fields)


@pytest.mark.parametrize(
    "fields, why",
    [
        ({"torch_dtype": torch.float16}, "needs a bfloat16 model"),
        ({"decode_context_parallel_size": 2}, "context parallelism"),
        ({"prefill_context_parallel_size": 2}, "context parallelism"),
        ({"tokens": 8}, "takes 32 .* got 4 x 9"),
        # DP attention: a rank keeps every head, whatever -tp says here
        (
            {"tensor_parallel_size": 4, "enable_dp_attention": True, "tokens": 8},
            "takes 32 .* got 4 x 9",
        ),
    ],
)
def test_startup_refusals(check, fields, why):
    prefix = "ATOM_M3_SPARSE_KV_NVFP4: with --index-cache-dtype nvfp4 it"
    with pytest.raises(ValueError, match=f"{prefix} .*{why}"):
        check(**fields)


def test_it_is_refused_over_the_transport_the_pool_runs_on(check):
    moriio = {"kv_connector": "moriio", "kv_role": "kv_producer"}
    with pytest.raises(ValueError, match="--index-cache-dtype fp8 only, .* nvfp4"):
        check(tokens=0, kv_transfer_config={**moriio, "moriio_backend": "fabric"})


@pytest.mark.parametrize(
    "arch, dtypes, why",
    [
        ("gfx1250", {**NVFP4, "kv_cache_dtype": "fp8"}, "needs --kv-cache-dtype nvfp4"),
        ("gfx1250", NVFP4, "need gfx950, got gfx1250"),
        ("gfx950", NVFP4, None),
    ],
)
def test_without_the_pool_the_dtype_means_what_it_did(monkeypatch, arch, dtypes, why):
    monkeypatch.delenv("ATOM_M3_SPARSE_KV_NVFP4", raising=False)
    if why is None:
        check_without_the_pool(arch=arch, **dtypes)
        return
    with pytest.raises(ValueError, match=why):
        check_without_the_pool(arch=arch, **dtypes)


M31 = {**sparse_hf(), "num_attention_heads": 64, "num_key_value_heads": KV_HEADS}


@pytest.mark.parametrize(
    "pool, arch, dtypes, runs",
    [
        ("1", "gfx1250", {"index_cache_dtype": "nvfp4"}, False),
        ("1", "gfx1250", {"index_cache_dtype": "fp8"}, True),
        ("0", "gfx950", NVFP4, True),
    ],
)
def test_beside_the_pool_indexer_context_parallelism_is_turned_off(
    monkeypatch, pool, arch, dtypes, runs
):
    """aiter has no context-parallel scorer for it: a slower run, not a refusal."""
    monkeypatch.setenv("ATOM_M3_SPARSE_KV_NVFP4", pool)
    monkeypatch.setenv("ATOM_M3_INDEXER_CP", "1")
    config = _m3(monkeypatch, hf=M31, arch=arch, tensor_parallel_size=4, **dtypes)
    assert config.index_cache_dtype == dtypes["index_cache_dtype"]
    assert config.dcp_config.indexer_dcp_only is runs


def test_beside_the_pool_no_scorer_state_is_kept(monkeypatch):
    monkeypatch.setenv("ATOM_M3_SPARSE_KV_NVFP4", "1")
    config = SimpleNamespace(index_cache_dtype="nvfp4")
    sizes = {"max_bs": 16, "max_qlen": 8, "num_idx_heads": KV_HEADS}
    assert allocate_index_scorers(config, "cpu", **sizes) == {}


@pytest.fixture(scope="module")
def topk():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.minimax_m3.index_topk")


@pytest.fixture
def scorers(topk, monkeypatch):
    """aiter's three index ops as stand-ins that note their arguments."""
    seen = SimpleNamespace(select=[], plane=torch.zeros(1))

    def note(name):
        return lambda *a, **k: setattr(seen, name, SimpleNamespace(args=a, kwargs=k))

    def score_plane(*args):
        seen.plane_args = args
        return seen.plane

    ops = note("prefill"), note("decode"), score_plane
    for name, stand_in in (
        ("_pool_index_ops", lambda: ops),
        ("_launch_select", lambda *a, **k: seen.select.append((a, k))),
        ("_compute_units", lambda _index: 256),
        ("get_gfx_runtime", lambda: "gfx1250"),
    ):
        monkeypatch.setattr(topk, name, stand_in)
    monkeypatch.setattr(topk.triton, "cdiv", lambda a, b: -(-a // b))
    monkeypatch.setattr(
        topk.triton, "next_power_of_2", lambda n: 1 << (n - 1).bit_length()
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    return seen


PAGES = torch.zeros(9, PAGE_BYTES, dtype=torch.uint8)
SELECTION = {
    "index_kv_cache": PAGES,
    "pool_index": True,
    "max_seq_len": 600,
    "topk": 16,
    "init_blocks": 0,
    "local_blocks": 1,
    "num_kv_heads": KV_HEADS,
    "sm_scale": 0.5,
}
EMIT = {"emit_sparse_block_table": True, "pages_per_block": 1, "block_page_stride": 1}


def check_views(data, scale):
    """The codes and the scales of ``PAGES``, 64 and 8 bytes a key."""
    assert data.shape == (9, BLOCK, 64) and data.stride() == (PAGE_BYTES, 64, 1)
    assert scale.shape == (9, BLOCK, 8) and scale.stride() == (PAGE_BYTES, 8, 1)
    assert data.data_ptr() == PAGES.data_ptr()
    assert scale.data_ptr() == PAGES.data_ptr() + BLOCK * 64


def test_a_prefill_is_scored_by_aiter_and_selected_as_ever(topk, scorers):
    q = torch.zeros(40, KV_HEADS, D, dtype=torch.bfloat16)
    table = torch.zeros(2, 5, dtype=torch.int32)
    starts, lens, cached = torch.tensor([0, 30, 40]), torch.ones(2), torch.zeros(2)
    ids, bt, ctx = topk.minimax_m3_index_topk(
        q,
        block_table=table,
        cu_seqlens_q=starts,
        seq_lens=lens,
        prefix_lens=cached,
        max_query_len=30,
        **SELECTION,
        **EMIT,
    )
    idx_q, data, scale, score, *rest = scorers.prefill.args
    assert idx_q is q
    check_views(data, scale)
    assert score.shape == (KV_HEADS, 40, 5) and score.dtype == torch.float32
    assert rest[0] is table and rest[1] is starts
    assert rest[2] is lens and rest[3] is cached
    assert rest[4:6] == [0.5, 30] and rest[6] >= 1
    ((args, _),) = scorers.select  # the selection and its table: this module's
    assert args[0] is score and args[1] is ids
    assert bt.shape == (40 * KV_HEADS, 16) and ctx.shape == (40 * KV_HEADS,)


def test_a_decode_step_is_aiter_s_scorer_and_selector(topk, scorers):
    q = torch.zeros(16, KV_HEADS, D, dtype=torch.bfloat16)
    table, lens = torch.zeros(2, 5, dtype=torch.int32), torch.ones(2)
    ids, bt, ctx = topk.minimax_m3_index_topk_decode(
        q, block_table=table, seq_lens=lens, max_query_len=8, **SELECTION, **EMIT
    )
    assert scorers.plane_args == (KV_HEADS, 16, 5, q.device)
    idx_q, data, scale, score, *rest = scorers.decode.args
    assert idx_q is q and score is scorers.plane
    check_views(data, scale)
    assert rest[0] is table and rest[1] is lens and rest[2:4] == [0.5, 8]
    assert rest[4] is ids and rest[5:] == [0, 1]
    emit = scorers.decode.kwargs
    assert emit.pop("sparse_bt") is bt and emit.pop("sparse_ctx") is ctx
    assert emit == {"pages_per_block": 1, "block_page_stride": 1}
    assert not scorers.select  # aiter has selected


def test_without_a_table_to_emit_a_decode_step_returns_the_ids(topk, scorers):
    q, table = torch.zeros(2, KV_HEADS, D), torch.zeros(2, 5)
    ids = topk.minimax_m3_index_topk_decode(
        q, block_table=table, seq_lens=torch.ones(2), **SELECTION
    )
    assert ids is scorers.decode.args[8] and scorers.decode.kwargs == {}
