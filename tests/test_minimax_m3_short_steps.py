# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The start's launches of what short prefill steps run
(ATOM_M3_INDEX_SCORE_FLYDSL_STEP_ROWS, `minimax_m3/short_steps.py`): which steps, on which
layer, with which operands, and when a start makes them. Stand-ins on the CPU; that they
leave a request no kernel to compile is tests/test_minimax_m3_short_steps_gpu.py's."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

HEADS, KV_HEADS, DIM = 8, 4, 128


@pytest.fixture(scope="module")
def m():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            builder=load("atom.model_ops.attentions.aiter_attention"),
            runner=load("atom.model_engine.model_runner"),
            short_steps=load("atom.model_ops.minimax_m3.short_steps"),
        )


def layer(**impl):
    """An indexed sparse attention with its caches bound."""
    impl = {"kv_nvfp4": True, "skip_index_topk": False, "indexer_cp_group": None} | impl
    impl |= {"num_heads": HEADS, "num_kv_heads": KV_HEADS, "head_dim": DIM}
    cache = {n: torch.zeros(1) for n in ("k_cache", "v_cache", "k_scale", "v_scale")}
    return SimpleNamespace(impl=SimpleNamespace(index_head_dim=DIM, **impl), **cache)


@pytest.mark.parametrize("planned", [True, False])
@pytest.mark.parametrize("mxfp8", [True, False])
def test_every_step_runs_the_layers_attention(m, monkeypatch, planned, mxfp8):
    module, runs = layer(), []

    def attention(q, k, v, *caches, fwd_ctx, **out):
        step = fwd_ctx.attn_metadata.sparse_attention_metadata
        runs.append((step, out))
        rows = step.num_prefill_tokens
        assert (k, v) == (None, None) and q.shape == (rows, HEADS, DIM)
        assert module.impl._index_q.shape == (rows, KV_HEADS, DIM)
        assert [id(c) for c in caches] == [
            id(module.k_cache),
            id(module.v_cache),
            id(module.k_scale),
            id(module.v_scale),
        ]
        assert set(out) == ({"quantized_output", "output_scale"} if mxfp8 else set())
        if mxfp8:
            assert out["quantized_output"].shape == q.shape
            assert out["output_scale"].shape == (rows, HEADS * DIM // 32)

    module.impl._sparse_prefill = lambda *a, **out: attention(
        *a[:-1], fwd_ctx=a[-1], **out
    )
    monkeypatch.setattr(
        m.short_steps,
        "make_sparse_prefill_metadata",
        lambda **step: SimpleNamespace(**step),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    plan = (lambda new, seq: (new.tolist(), seq.tolist())) if planned else None
    m.short_steps.warm_up(module, plan, mxfp8)
    assert module.impl._index_q is None
    assert len(runs) == len(m.short_steps.STEPS)
    for (step, _), (new, blocks) in zip(runs, m.short_steps.STEPS):
        assert step.cu_seqlens_q.diff().tolist() == list(new)
        assert step.seq_lens.tolist() == [blocks * 128] * len(new)
        assert step.block_table.shape == (len(new), blocks)
        assert not step.block_table.any()  # the first page
        assert (step.max_query_len, step.max_seq_len) == (max(new), blocks * 128)
        made = (list(new), [blocks * 128] * len(new))
        assert step.score_plan == (made if planned else None)
        assert all(blocks * 128 >= n for n in new)


def test_the_steps_have_every_width_of_the_selector(m):
    """Windows of 2, 4, ... 12 strips of 128 blocks (`kernels/block_topk.WINDOW_STRIPS`)."""
    widths = {-(-blocks // 256) for _, blocks in m.short_steps.STEPS}
    assert widths == set(range(1, 7))


CP = {"indexer_cp_group": "a group"}


@pytest.mark.parametrize(
    "step_rows, shards, layers, warmed",
    [
        ("128", 1, [{}, {}], 0),
        ("128", 1, [{"skip_index_topk": True}, {}], 1),  # the first that selects
        ("0", 1, [{}], None),
        ("128", 2, [{}], None),  # a sharded index cache
        ("128", 1, [CP, CP], None),  # index heads over the ranks
        ("128", 1, [{"kv_nvfp4": False}], None),
    ],
)
def test_one_layer_of_a_server_that_asks(
    m, monkeypatch, step_rows, shards, layers, warmed
):
    monkeypatch.setenv("ATOM_M3_INDEX_SCORE_FLYDSL_STEP_ROWS", step_rows)
    monkeypatch.setenv("ATOM_MINIMAX_M3_PA_MXFP8_OUT", "1")
    builder = object.__new__(m.builder.AiterAttentionMetadataBuilder)
    layers = [layer(**impl) for impl in layers]
    rows = {id(module): module for module in layers}
    monkeypatch.setattr(builder, "_has_sparse_attention", True, raising=False)
    monkeypatch.setattr(builder, "_index_shards", shards, raising=False)
    monkeypatch.setattr(builder, "_plan_scores", "planner", raising=False)
    monkeypatch.setattr(
        type(builder), "pool_rows", {m.builder.INDEX_ROWS: rows.values()}, raising=False
    )
    calls = []
    monkeypatch.setattr(m.short_steps, "warm_up", lambda *a: calls.append(a))
    builder.warm_up_prefill_attention()
    assert calls == ([] if warmed is None else [(layers[warmed], "planner", True)])


@pytest.mark.parametrize("decode_only", [False, True])
def test_a_start_warms_up_after_its_graphs(m, monkeypatch, decode_only):
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    done = []
    runner = SimpleNamespace(
        config=SimpleNamespace(disagg_is_decode=decode_only),
        attn_metadata_builder=SimpleNamespace(
            supports_token_graph=True,
            warm_up_prefill_attention=lambda: done.append("attention"),
        ),
        _fv_ring=[0],
        _record_tr_graphs=lambda: done.append("token graphs"),
        _record_prefill_req_graphs=lambda: done.append("request graphs"),
    )
    m.runner.ModelRunner._record_prefill_graphs(runner)
    graphs = ["token graphs", "request graphs"]
    assert done == ([] if decode_only else [*graphs, "attention"])
