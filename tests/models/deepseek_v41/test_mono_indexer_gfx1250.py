# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The gfx1250 standalone indexer (``mono.gfx1250.indexer``) against the native FP4 NATURAL path (OPUS
``mqa_logits_mxfp4`` + ``top_k_per_row_decode(stable=True)``) and graph replay."""

import os
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or "gfx1250" not in getattr(torch.cuda.get_device_properties(0), "gcnArchName", ""),
    reason="gfx1250 required",
)

NATURAL = "natural"


def make_case(
    rows,
    context,
    ratio,
    *,
    candidate=False,
    reindex=False,
    qlen=1,
    pad=True,
    max_len=None,
):
    from aiter.tuned_gemm import tgemm

    from atom.model_ops.attentions.pool_layout.v41_pool_geometry import V41PoolGeometry
    from atom.model_ops.blockscale import (
        quantize_fp4,
        quantize_fp8,
    )
    from atom.model_ops.deepseek_v41.candidate_table import bind_candidates
    from atom.model_ops.deepseek_v41.index_plane import IndexUnits
    from atom.model_ops.deepseek_v41.paged_scoring import (
        quantize_query_fp4,
        score_topk_quantized,
    )
    from atom.model_ops.deepseek_v41.rotary import RotaryEmbedding
    from atom.model_ops.fp4_mqa_ragged_metadata import Fp4MqaRaggedMetadata
    from atom.models.deepseek_v41.config import AttentionMode, LayerAttentionSpec
    from atom.models.deepseek_v41.mono.gfx1250.indexer import Gfx1250MonoIndexer

    torch.manual_seed(304241 + rows + context)
    dev = "cuda"
    layer = 24 if reindex else 20 if candidate else 2
    spec = LayerAttentionSpec(
        layer,
        ratio,
        AttentionMode.REINDEX if reindex else AttentionMode.FULL,
        kv_owner=20 if reindex or candidate else 2,
        topk_owner=layer,
        candidate_owner=20 if candidate or reindex else None,
    )
    raw = torch.randn(128, 32, 40, 32, device=dev).bfloat16() * 0.03
    amax = raw.float().abs().amax((1, 3))
    ws = (2 ** torch.ceil(torch.log2(amax / 448))).to(torch.float8_e8m0fnu)
    w = (
        (raw.float() / ws.float()[:, None, :, None])
        .to(torch.float8_e4m3fn)
        .reshape(4096, 1280)
        .contiguous()
    )
    iw = torch.randn(32, 5120, device=dev).bfloat16() * 0.03
    indexer = SimpleNamespace(
        spec=spec, heads=32, head_dim=128, topk=512, block_size=8, topk_blocks=2048, weights_scale=1 / 64,
        wq_b=SimpleNamespace(weight=w, weight_scale=ws),
        weights_proj=SimpleNamespace(weight=iw),
    )  # fmt: skip

    def publish(selected, chosen, step):
        step.selected[layer] = selected.unsqueeze(0)
        if chosen is not None:
            step.candidates[layer] = chosen

    indexer._publish = publish
    rope = RotaryEmbedding(
        64,
        context + 128,
        base=160000.0,
        original_length=65536,
        factor=16.0,
        beta_fast=32,
        beta_slow=1,
    ).cuda()
    model = SimpleNamespace(
        layers=[SimpleNamespace(attn=SimpleNamespace(indexer=indexer, spec=spec))],
        global_rope=rope,
        window_rope=rope,
    )
    runner = Gfx1250MonoIndexer(model, max_len or context + 128)
    geo = V41PoolGeometry(
        40, ((2, 2), (8, 2), (14, 2), (20, 1)), 128, 128, 512, 128,
        index_topk=512, index_block_rows=8, index_fp4=True, index_layout=NATURAL,
        kv_dtype="fp4" if qlen == 6 else "bf16",
    )  # fmt: skip
    width = ((context + 128 + 127) // 128) * 128 // ratio
    pages = width // geo.rows_per_page(ratio)
    table = torch.randperm(pages, device=dev, dtype=torch.int32).unsqueeze(0)
    batch = torch.arange(rows, device=dev, dtype=torch.int32) // qlen
    table = table.repeat(int(batch[-1]) + 1, 1)
    positions = torch.full((rows,), context - 1, device=dev, dtype=torch.int64)
    positions += torch.arange(rows, device=dev) % qlen
    visible = ((positions + 1) // ratio).int()
    if pad and rows > 1:
        batch[-1] = -1
        positions[-1] = 0
        visible[-1] = 0
    step = SimpleNamespace(
        batch_ids=batch, slots=torch.arange(table.shape[0], device=dev, dtype=torch.int32), positions=positions,
        block_tables=table, visible={ratio: visible}, selected={}, candidates={}, candidate_blocks={}, decode=True,
        running_tokens=rows, requests=(1,),
    )  # fmt: skip
    values, scales = quantize_fp4(
        torch.randn(width, 128, device=dev).bfloat16(),
        group_size=32,
        scale_dtype=torch.float8_e8m0fnu,
    )
    values, scales = (
        values.view(torch.uint8).contiguous(),
        scales.view(torch.uint8).contiguous(),
    )
    units = IndexUnits(values.view(-1, 8, 64), scales.view(-1, 8, 4), NATURAL)
    cache = SimpleNamespace(
        geometry=geo, num_pages=pages, kv_fp8=False, packed=geo.packed, index_units={spec.kv_owner: units},
        rope_positions=lambda step: step.positions,
    )  # fmt: skip

    def candidates(step, source, ratio):
        if source not in step.candidate_blocks:
            step.candidate_blocks[source] = bind_candidates(
                step.candidates[source],
                table,
                batch,
                geo.index_blocks_per_page(ratio),
                visible,
                rows_per_block=8,
            )
        return step.candidate_blocks[source]

    cache.candidate_blocks = candidates
    if reindex:
        count = min(2048, (int(visible.max()) + 7) // 8)
        ids = torch.linspace(
            0, max((int(visible.max()) - 1) // 8, 0), count, device=dev
        ).int()
        chosen = torch.full((rows, 2048), -1, device=dev, dtype=torch.int32)
        chosen[:, :count] = ids
        if pad and rows > 1:
            chosen[-1] = -1
        step.candidates[20] = chosen
    hidden = torch.randn(1, rows, 5120, device=dev).bfloat16()
    qr, qrs = quantize_fp8(torch.randn(1, rows, 1280, device=dev).bfloat16())

    def native(query_override=None, weights_override=None):
        # (aiter's group32 FP8 GEMM is gfx950-only: the MXFP8 product in FP32 here)
        xq = qr[0].float().view(rows, 40, 32) * qrs[0].float().view(rows, 40, 1)
        wq = w.float().view(128, 32, 40, 32) * ws.float().view(128, 1, 40, 1)
        query = (
            (xq.view(rows, 1280) @ wq.view(4096, 1280).T).bfloat16().view(rows, 32, 128)
        )
        weights = (
            tgemm.mm(hidden, iw, None, otype=torch.bfloat16)[0]
            if weights_override is None
            else weights_override
        )
        q = (
            quantize_query_fp4(query, rope, positions, layout=NATURAL)
            if query_override is None
            else query_override
        )
        sq = qlen if rows % qlen == 0 and not pad else 1
        st = table if sq == qlen else table[batch.clamp_min(0).long()]
        ragged = (
            None
            if reindex
            else Fp4MqaRaggedMetadata(
                (torch.arange(st.shape[0] + 1, device=dev, dtype=torch.int32) * sq).clamp_max(rows),
                sq, st, geo.index_blocks_per_page(ratio),
            )
        )  # fmt: skip
        return q, weights, query, score_topk_quantized(
            q, weights, units, None, visible, topk=512, weight_scale=1 / 64, ragged=ragged,
            candidates=candidates(step, 20, ratio) if reindex else None, block_size=8,
            candidate_count=2048 if candidate else 0,
        )  # fmt: skip

    return SimpleNamespace(
        runner=runner, indexer=indexer, hidden=hidden, qr=qr, qrs=qrs, cache=cache, step=step, rope=rope,
        native=native, positions=positions, units=units, geo=geo, table=table, batch=batch, visible=visible,
        w=w, ws=ws, iw=iw, candidates=candidates, ratio=ratio, qlen=qlen, pad=pad,
    )  # fmt: skip


CASES = [
    (1, 8192, 2, False, False, 1),
    (8, 8192, 1, True, False, 1),
    (24, 8192, 1, False, True, 1),
    (40, 163840, 2, False, False, 1),
    (16, 163840, 1, False, True, 1),
    (13, 8192, 2, False, False, 6),
    (40, 163840, 1, True, False, 6),
    (64, 8192, 2, False, False, 1),
    (6, 8192, 1, False, True, 6),
    (48, 163840, 2, False, False, 6),
    (64, 163840, 1, True, False, 6),
    (64, 163840, 1, False, True, 6),
    (60, 32768, 1, True, False, 6),
]


@pytest.mark.parametrize("rows,context,ratio,candidate,reindex,qlen", CASES)
def test_gfx1250_indexer_matches_native_and_graph(
    rows, context, ratio, candidate, reindex, qlen, mixed=False
):
    case = make_case(
        rows, context, ratio, candidate=candidate, reindex=reindex, qlen=qlen
    )
    if mixed:
        lengths = torch.tensor(
            [1, 511, 512, 513, 8191, 8192, 8193, 16383, 16384, 16385, 32767, 65536, 81920, 4096, 32768, 1024, 0],
            dtype=torch.int32, device="cuda",
        )  # fmt: skip
        case.step.visible[ratio].copy_(lengths)
        case.step.positions.copy_((lengths.long() * ratio - 1).clamp_min(0))
    r = case.runner
    assert r.prepare(rows)

    def run():
        r.begin_step(rows, case.cache, case.step)
        assert r.run(
            case.indexer,
            case.hidden,
            case.qr,
            case.qrs,
            case.cache,
            case.step,
            case.rope,
        )

    def check():
        q, _w, _query, _sel = case.native()
        mq = (r.q4[:rows].unsqueeze(1), r.qs4[:rows].unsqueeze(1))
        # query: FP32 sum order may move a BF16 midpoint (scales bit-equal, values within 0.2 %)
        smis = (mq[1] != q[1].view(torch.uint8)).sum().item()
        assert smis <= max(1, q[1].numel() // 2000), smis
        vmis = (mq[0] != q[0].view(torch.uint8)).sum().item()
        assert vmis <= max(0.002 * q[0].numel(), 16), vmis
        ref_iw = (
            (case.hidden[0].float() @ case.indexer.weights_proj.weight.float().T)
            .bfloat16()
            .float()
        )
        torch.testing.assert_close(r.iwo[:rows].float(), ref_iw, rtol=0.008, atol=1e-6)
        # the scorer and selection on the same query and head weights: exact
        _, _, _, (same, chosen) = case.native(mq, r.iwo[:rows])
        got = case.step.selected[case.indexer.spec.layer_id][0]
        assert torch.equal(got, same), (got != same).sum().item()
        if chosen is not None:
            mine = case.step.candidates[case.indexer.spec.layer_id]
            bad = (mine != chosen).any(1).nonzero().flatten().tolist()
            if bad and os.environ.get("IXDBG"):
                b0 = bad[0]
                d = (mine[b0] != chosen[b0]).nonzero().flatten()
                print(
                    "bad rows",
                    bad,
                    "row",
                    b0,
                    "vis",
                    case.step.visible[ratio][b0].item(),
                    "first diff",
                    d[:8].tolist(),
                )
                print(
                    "mine", mine[b0, d[:8]].tolist(), "ref", chosen[b0, d[:8]].tolist()
                )
                print(
                    "counts mine",
                    (mine[b0] >= 0).sum().item(),
                    "ref",
                    (chosen[b0] >= 0).sum().item(),
                )
            assert not bad, bad

    run()
    torch.cuda.synchronize()
    check()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    case.hidden.mul_(0.8)
    graph.replay()
    torch.cuda.synchronize()
    check()


@pytest.mark.parametrize("ratio,candidate", [(2, False), (1, True)])
def test_gfx1250_indexer_mixed_selection_depths(ratio, candidate):
    test_gfx1250_indexer_matches_native_and_graph(
        17, 163840, ratio, candidate, False, 1, mixed=True
    )


@pytest.mark.parametrize("rows,context,ratio", [(1, 1024, 1), (8, 2048, 2)])
def test_gfx1250_indexer_short_contexts(rows, context, ratio):
    test_gfx1250_indexer_matches_native_and_graph(rows, context, ratio, False, False, 1)


@pytest.mark.parametrize("rows", [72, 384])
def test_tiled_graph_and_tail(rows, monkeypatch):
    from atom.models.deepseek_v41.mono.gfx1250.indexer import Gfx1250MonoIndexer

    monkeypatch.delenv("ATOM_GFX1250_IX_IOD", raising=False)
    c = make_case(rows, 16512, 1, candidate=True, qlen=6, pad=False)
    r = Gfx1250MonoIndexer(c.runner.model, 16640, 384, precompile=[rows])
    assert r.prepare(rows) and not r.prepare(385)
    assert r.ilog.shape[0] == 65

    def run():
        r.begin_step(rows, c.cache, c.step)
        assert r.run(c.indexer, c.hidden, c.qr, c.qrs, c.cache, c.step, c.rope)

    run()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run()
    c.hidden.mul_(0.75)
    c.table[:, :2] = c.table[:, :2].flip(1)
    g.replay()
    q = (r.q4[:rows].unsqueeze(1), r.qs4[:rows].unsqueeze(1))
    _, _, _, (ref, ids) = c.native(q, r.iwo[:rows])
    assert torch.equal(c.step.selected[20][0], ref)
    assert torch.equal(c.step.candidates[20], ids)
    assert r.timeouts() == 0


@pytest.mark.parametrize("rpp", [64, 128])
def test_resolved_table_graph_tail_and_stale_slots(rpp):
    from atom.models.deepseek_v41.mono.gfx1250.iod_table import resolve

    ids = torch.tensor([[2, 1, 4, 0, 3, -1, 5000, 0]], dtype=torch.int32, device="cuda")
    votes = torch.tensor([-17, -16, 17, -15, 0], dtype=torch.int32, device="cuda")
    source = ids[:, :7]
    resolve(source, votes, rpp)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        table = resolve(source, votes, rpp)
    for _ in range(2):
        g.replay()
        data = table.cpu().view(-1, 2, 128 // rpp)
        for group in data:
            flip = int(group[0, 0] >> 30)
            assert (group >> 30 == flip).all()
            if flip:
                group.copy_(group.flip(0))
        assert (data.flatten() & 0x3FFFFFFF).tolist() == [
            x if 0 <= x < 5 else 0 for x in source.flatten().tolist()
        ] + [0]
        votes.neg_()


@pytest.mark.parametrize("rows", [48, 96])
def test_hybrid_projection_exact(rows):
    from atom.model_ops.indexer.query import project_query_fp4
    from atom.models.deepseek_v41.mono.gfx1250.kernels.ix_query import project

    c = make_case(rows, 8192, 2, qlen=6, pad=False)
    cs = torch.cat((c.rope.cos_cache, c.rope.sin_cache), dim=-1).contiguous()
    c.rope.cos_sin_cache = cs
    query = torch.randn((rows, 32, 128), dtype=torch.bfloat16, device="cuda")
    expected, weights = project_query_fp4(query, c.rope, c.positions, c.hidden[0], c.iw)
    got, actual = project(query, c.positions, cs, c.hidden, c.iw)
    for a, b in zip(got, expected):
        assert torch.equal(a, b)
    assert torch.equal(weights, actual)


def test_negative_score_merge_padding():
    # Every weight is negative. Padded keys must never beat valid
    # negative scores when merging the survivor lists.
    c = make_case(6, 307200, 2, qlen=6, pad=False, max_len=1048576)
    c.hidden.fill_(1.0)
    c.iw.fill_(-0.001)
    r = c.runner
    r.begin_step(6, c.cache, c.step)
    assert r.run(c.indexer, c.hidden, c.qr, c.qrs, c.cache, c.step, c.rope)
    q = (r.q4[:6].unsqueeze(1), r.qs4[:6].unsqueeze(1))
    _, _, _, (reference, _) = c.native(q, r.iwo[:6])
    assert (reference >= 0).all()
    assert torch.equal(c.step.selected[2][0], reference)


def test_gfx1250_indexer_declines_wide_steps():
    case = make_case(8, 8192, 1)
    assert not case.runner.prepare(65)


@pytest.mark.parametrize("world", [4, 8, 16])
def test_dep_rank_local_decode(monkeypatch, world):
    import sys

    from atom.models.deepseek_v41.mono import decode_step
    from atom.models.deepseek_v41.mono.gfx1250 import index_dispatch as dispatch

    # A DEP worker has local TP1. Loading the whole-step expert planes
    # would ask for a nonexistent TP1 manifest before the first launch.
    monkeypatch.setitem(
        sys.modules, "atom.models.deepseek_v41.mono.gfx1250.weights.planes", None
    )
    config = SimpleNamespace(
        data_parallel_size=world,
        tensor_parallel_size=1,
        enable_dp_attention=True,
        enable_expert_parallel=True,
        index_cache_dtype="fp4",
        index_cache_layout=NATURAL,
        max_model_len=1048576,
        speculative_config=SimpleNamespace(num_speculative_tokens=5),
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=[1]),
    )
    for name in ("ROC_GLOBAL_CU_MASK", "HSA_CU_MASK", "HIP_CU_MASK"):
        monkeypatch.delenv(name, raising=False)
    assert dispatch.refusal(config) is None
    config.weight_cache_session = {}
    assert dispatch.refusal(config) == "reloadable weight cache"
    config.weight_cache_session = None
    config.decode_context_parallel_size = 2
    assert dispatch.refusal(config) == "sharded decode context"
    config.decode_context_parallel_size = 1
    config.index_cache_layout = "mfma"
    assert dispatch.refusal(config) is not None
    config.index_cache_layout = NATURAL
    monkeypatch.setenv("HSA_CU_MASK", "0:0-127")
    assert "masked device" in dispatch.refusal(config)
    monkeypatch.delenv("HSA_CU_MASK")
    monkeypatch.delenv("ATOM_GFX1250_IX_IOD", raising=False)
    c = make_case(6, 8192, 2, qlen=6, pad=False)
    ctx = SimpleNamespace(
        context=SimpleNamespace(is_prefill=False, running_tokens_are_unified=False),
        ubatch_slices=None,
        attn_metadata=SimpleNamespace(step=c.step, cache=c.cache),
    )
    for mod in (dispatch, decode_step):
        monkeypatch.setattr(mod, "get_forward_context", lambda: ctx)

    class Local(torch.nn.Module):
        def forward(self, ids, positions):
            runner = getattr(c.step, "indexer", None)
            if runner is None:
                return False
            assert runner.rows == ids.numel() == 6
            return runner.run(c.indexer, c.hidden, c.qr, c.qrs, c.cache, c.step, c.rope)

    model = Local()
    model.layers = c.runner.model.layers
    model.global_rope = model.window_rope = c.rope
    wrapped = dispatch.install_indexer(model, config)
    assert wrapped(c.batch, c.positions)
    assert c.step.indexer is None
    assert wrapped._ix.runner.timeouts() == 0
    assert not wrapped(torch.zeros(65, device="cuda"), c.positions)
    ctx.context.is_prefill = True
    assert not wrapped(c.batch, c.positions)


@pytest.mark.parametrize("ratio,producer", [(2, False), (1, True)])
def test_iod_mixed_lengths_and_graph(monkeypatch, ratio, producer):
    from atom.models.deepseek_v41.mono.gfx1250 import iod_probe

    # A deterministic adversarial map: ties, unclassified pages, and both
    # orientations. The real probe depends on the state of L2.
    def preferences(units, rpp):
        n = units.values.numel() // (64 * rpp)
        return (torch.arange(n, dtype=torch.int32, device="cuda") % 3 - 1) * 16

    monkeypatch.setenv("ATOM_GFX1250_IX_IOD", "1")
    monkeypatch.setattr(iod_probe, "page_homes", preferences)
    test_gfx1250_indexer_matches_native_and_graph(
        17, 163840, ratio, producer, False, 1, mixed=True
    )


def test_iod_unknown_pages_fall_back(monkeypatch):
    from atom.models.deepseek_v41.mono.gfx1250 import iod_probe

    monkeypatch.setenv("ATOM_GFX1250_IX_IOD", "1")
    monkeypatch.setattr(
        iod_probe, "page_homes", lambda units, rpp: units.values.new_zeros(1)
    )
    c = make_case(6, 8192, 2, qlen=6, pad=False)
    r = c.runner
    r.begin_step(6, c.cache, c.step)
    assert not r.run(c.indexer, c.hidden, c.qr, c.qrs, c.cache, c.step, c.rope)
    assert not r._fast
